import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import heapq
from typing import Dict, List, Tuple, Set
import copy

class TrafficNetwork:  
    def __init__(self, network_file: str, demand_file: str):
        """初始化网络和需求数据"""
        # 读取网络文件
        with open(network_file, 'r', encoding='utf-8') as f:
            network_data = json.load(f)
        # 读取需求文件
        with open(demand_file, 'r', encoding='utf-8') as f:
            demand_data = json.load(f)
        # 解析节点 - 适配实际的JSON结构
        links_data = network_data['links']
        self.nodes = links_data['name']
        self.node_x = dict(zip(self.nodes, links_data['x']))
        self.node_y = dict(zip(self.nodes, links_data['y']))
        self.node_index = {name: i for i, name in enumerate(self.nodes)}
        # 解析路段（双向）
        self.links = []
        self.link_capacity = {}
        self.link_speed = {}
        self.link_length = {}
        self.link_free_time = {}
        for i, between in enumerate(links_data['between']):
            from_node = between[0]
            to_node = between[1]
            capacity = links_data['capacity'][i]
            speed = links_data['speedmax'][i]        
            # 计算路段长度
            length = np.sqrt((self.node_x[to_node] - self.node_x[from_node])**2 + 
                           (self.node_y[to_node] - self.node_y[from_node])**2)           
            # 自由流行程时间（小时）
            free_time = length / speed          
            # 双向路段
            for direction in [(from_node, to_node), (to_node, from_node)]:
                self.links.append(direction)
                self.link_capacity[direction] = capacity
                self.link_speed[direction] = speed
                self.link_length[direction] = length
                self.link_free_time[direction] = free_time     
        # 解析需求
        self.od_demand = {}
        for i in range(len(demand_data['from'])):
            origin = demand_data['from'][i]
            destination = demand_data['to'][i]
            amount = demand_data['amount'][i]
            self.od_demand[(origin, destination)] = amount      
        # 初始化流量
        self.link_flow = {link: 0.0 for link in self.links}    
        # 构建邻接表
        self.adjacency = {node: [] for node in self.nodes}
        for link in self.links:
            self.adjacency[link[0]].append(link[1])  

    def travel_time(self, link: Tuple[str, str], flow: float = None) -> float:
        """
        计算路段行程时间（带容量约束）
        t(q) = t0 * (1 + (q/cap)^2)
        如果流量超过容量，使用惩罚项
        """
        if flow is None:
            flow = self.link_flow[link]      
        t0 = self.link_free_time[link]
        capacity = self.link_capacity[link]
        
        # 限制流量不超过容量的合理倍数（例如1.5倍）
        # 超过容量时，使用更陡峭的惩罚函数
        if flow > capacity:
            # 超容量惩罚：使用更高的指数
            return t0 * (1 + (flow / capacity) ** 4)
        else:
            return t0 * (1 + (flow / capacity) ** 2)

    def travel_time_derivative(self, link: Tuple[str, str], flow: float = None) -> float:
        if flow is None:
            flow = self.link_flow[link]
        
        t0 = self.link_free_time[link]
        capacity = self.link_capacity[link]
        
        if flow > capacity:
            return t0 * 4 * (flow ** 3) / (capacity ** 4)
        else:
            return t0 * 2 * flow / (capacity ** 2)

    def dijkstra(self, origin: str, flow_dict: Dict = None) -> Tuple[Dict, Dict]:
        """
        Dijkstra最短路径算法
        返回：距离字典和前驱节点字典
        """
        if flow_dict is None:
            flow_dict = self.link_flow
        
        # 初始化
        distance = {node: float('inf') for node in self.nodes}
        predecessor = {node: None for node in self.nodes}
        distance[origin] = 0
        
        # 优先队列：(距离, 节点)
        pq = [(0, origin)]
        visited = set()
        
        while pq:
            current_dist, current_node = heapq.heappop(pq)         
            if current_node in visited:
                continue          
            visited.add(current_node)      
            # 遍历邻居
            for neighbor in self.adjacency[current_node]:
                if neighbor in visited:
                    continue    
                link = (current_node, neighbor)
                link_time = self.travel_time(link, flow_dict[link])
                new_dist = current_dist + link_time         
                if new_dist < distance[neighbor]:
                    distance[neighbor] = new_dist
                    predecessor[neighbor] = current_node
                    heapq.heappush(pq, (new_dist, neighbor))
        return distance, predecessor

    def get_path(self, origin: str, destination: str, predecessor: Dict) -> List[Tuple[str, str]]:
        """根据前驱节点字典获取路径（路段列表）"""
        if predecessor[destination] is None:
            return []
        path = []
        current = destination
        while predecessor[current] is not None:
            path.append((predecessor[current], current))
            current = predecessor[current]     
        path.reverse()
        return path

    def all_or_nothing_assignment(self, flow_dict: Dict = None) -> Dict:
        """
        全有全无分配（带容量约束）
        """
        if flow_dict is None:
            flow_dict = self.link_flow  
        # 初始化新流量为0
        new_flow = {link: 0.0 for link in self.links}   
        # 对每个OD对
        for (origin, destination), demand in self.od_demand.items():
            # 计算最短路径
            _, predecessor = self.dijkstra(origin, flow_dict)
            path = self.get_path(origin, destination, predecessor)  
            
            # 检查路径容量限制
            if path:
                # 找到路径上的最小剩余容量
                min_remaining = float('inf')
                for link in path:
                    remaining = self.link_capacity[link] - flow_dict.get(link, 0)
                    min_remaining = min(min_remaining, remaining)
                
                # 分配流量，但不超过路径容量
                allocated = min(demand, max(0, min_remaining))
                for link in path:
                    new_flow[link] += allocated
        
        return new_flow

    def incremental_assignment(self, n_iterations: int = 10) -> Dict:
        # 初始化流量为0
        self.link_flow = {link: 0.0 for link in self.links} 
        # 分n次分配
        for iteration in range(n_iterations):
            print(f"增量分配 - 迭代 {iteration + 1}/{n_iterations}")           
            # 计算本次分配的需求比例
            fraction = 1.0 / n_iterations         
            # 对每个OD对
            for (origin, destination), total_demand in self.od_demand.items():
                demand = total_demand * fraction            
                # 基于当前流量计算最短路径
                _, predecessor = self.dijkstra(origin, self.link_flow)
                path = self.get_path(origin, destination, predecessor)          
                
                # 检查路径容量并分配
                if path:
                    # 找到路径上的最小剩余容量
                    min_remaining = float('inf')
                    for link in path:
                        remaining = self.link_capacity[link] - self.link_flow[link]
                        min_remaining = min(min_remaining, remaining)
                    
                    # 分配流量，但不超过剩余容量
                    allocated = min(demand, max(0, min_remaining))
                    for link in path:
                        self.link_flow[link] += allocated

        return self.link_flow

    def frank_wolfe_assignment(self, max_iterations: int = 50, tolerance: float = 1e-4) -> Dict:
        # 初始化：全有全无分配
        print("Frank-Wolfe - 初始化（全有全无分配）")
        self.link_flow = self.all_or_nothing_assignment({link: 0.0 for link in self.links}) 
        
        for iteration in range(max_iterations):
            print(f"Frank-Wolfe - 迭代 {iteration + 1}/{max_iterations}")      
            # Step 1: 基于当前流量进行全有全无分配，得到辅助流量
            auxiliary_flow = self.all_or_nothing_assignment(self.link_flow) 
            # Step 2: 线性搜索找最优步长
            alpha = self.line_search(self.link_flow, auxiliary_flow)            
            # Step 3: 更新流量（确保不超过容量）
            new_flow = {}
            max_change = 0
            for link in self.links:
                proposed_flow = self.link_flow[link] + alpha * (auxiliary_flow[link] - self.link_flow[link])
                # 限制流量不超过容量的1.2倍（允许轻微超载但有限制）
                new_flow[link] = min(proposed_flow, self.link_capacity[link] * 1.2)
                change = abs(new_flow[link] - self.link_flow[link])
                max_change = max(max_change, change)           
            
            self.link_flow = new_flow           
            # 检查收敛
            print(f"  步长 α = {alpha:.6f}, 最大流量变化 = {max_change:.2f}")
            if max_change < tolerance:
                print(f"收敛于迭代 {iteration + 1}")
                break       
        
        return self.link_flow    

    def line_search(self, current_flow: Dict, auxiliary_flow: Dict, n_points: int = 20) -> float:
        best_alpha = 0
        best_objective = self.objective_function(current_flow)
        
        for i in range(1, n_points + 1):
            alpha = i / n_points 
            # 计算测试流量
            test_flow = {}
            for link in self.links:
                proposed = current_flow[link] + alpha * (auxiliary_flow[link] - current_flow[link])
                # 在线性搜索中也考虑容量约束
                test_flow[link] = min(proposed, self.link_capacity[link] * 1.2)
            
            # 计算目标函数值
            objective = self.objective_function(test_flow)
            if objective < best_objective:
                best_objective = objective
                best_alpha = alpha
        
        return best_alpha if best_alpha > 0 else 1.0 / n_points

    def objective_function(self, flow_dict: Dict) -> float:
        """
        计算目标函数值（带容量惩罚）
        Z = sum over all links of integral from 0 to q of t(x)dx
        """
        total = 0
        for link in self.links:
            q = flow_dict[link]
            t0 = self.link_free_time[link]
            cap = self.link_capacity[link]
            
            if q > cap:
                # 超容量部分使用更高的惩罚
                # 分两段积分：0到cap，cap到q
                integral_normal = t0 * (cap + cap**3 / (3 * cap**2))
                excess = q - cap
                integral_excess = t0 * (excess + excess**5 / (5 * cap**4))
                integral = integral_normal + integral_excess
            else:
                integral = t0 * (q + q**3 / (3 * cap**2))
            
            total += integral
        
        return total

    def calculate_total_travel_time(self) -> float:
        """计算总行程时间"""
        total_time = 0
        for link in self.links:
            flow = self.link_flow[link]
            time = self.travel_time(link, flow)
            total_time += flow * time
        
        return total_time

    def visualize_network(self, title: str = "交通网络", save_file: str = None):
        """可视化网络和流量"""
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 支持中文
        plt.rcParams['axes.unicode_minus'] = False
        
        plt.figure(figsize=(14, 10))
        
        # 绘制节点
        for node in self.nodes:
            x, y = self.node_x[node], self.node_y[node]
            plt.plot(x, y, 'o', markersize=20, color='lightblue', zorder=3)
            plt.text(x, y, node, ha='center', va='center', fontsize=14, fontweight='bold', zorder=4)
        
        # 绘制路段和流量
        drawn_pairs = set()
        for link in self.links:
            from_node, to_node = link
            
            # 避免重复绘制双向路段
            pair = tuple(sorted([from_node, to_node]))
            if pair in drawn_pairs:
                continue
            drawn_pairs.add(pair)
            
            x1, y1 = self.node_x[from_node], self.node_y[from_node]
            x2, y2 = self.node_x[to_node], self.node_y[to_node]
            
            # 绘制路段
            plt.plot([x1, x2], [y1, y2], 'k-', linewidth=2, alpha=0.3, zorder=1)
            
            # 计算中点位置
            mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
            
            # 获取双向流量
            flow1 = self.link_flow.get((from_node, to_node), 0)
            flow2 = self.link_flow.get((to_node, from_node), 0)
            capacity = self.link_capacity.get((from_node, to_node), 1)
            
            # 标注流量（偏移显示双向流量）
            offset = 0.5
            dx, dy = x2 - x1, y2 - y1
            length = np.sqrt(dx**2 + dy**2)
            if length > 0:
                perp_x, perp_y = -dy / length * offset, dx / length * offset
                
                # 方向1的流量
                if flow1 > 0:
                    util1 = (flow1 / capacity) * 100
                    color1 = 'red' if util1 > 100 else 'yellow' if util1 > 80 else 'lightgreen'
                    plt.text(mid_x + perp_x, mid_y + perp_y, 
                            f'{from_node}->{to_node}: {flow1:.0f}\n({util1:.0f}%)',
                            ha='center', va='bottom', fontsize=8, 
                            bbox=dict(boxstyle='round,pad=0.3', facecolor=color1, alpha=0.7),
                            zorder=2)
                
                # 方向2的流量
                if flow2 > 0:
                    util2 = (flow2 / capacity) * 100
                    color2 = 'red' if util2 > 100 else 'yellow' if util2 > 80 else 'lightgreen'
                    plt.text(mid_x - perp_x, mid_y - perp_y, 
                            f'{to_node}->{from_node}: {flow2:.0f}\n({util2:.0f}%)',
                            ha='center', va='top', fontsize=8,
                            bbox=dict(boxstyle='round,pad=0.3', facecolor=color2, alpha=0.7),
                            zorder=2)
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('X (km)', fontsize=12)
        plt.ylabel('Y (km)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.tight_layout()
        
        if save_file:
            plt.savefig(save_file, dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形，避免重叠

    def print_results(self, algorithm_name: str):
        """打印分配结果"""
        print(f"\n{'='*60}")
        print(f"{algorithm_name} - 分配结果")
        print(f"{'='*60}")
        
        # 打印路段流量
        print("\n路段流量：")
        print(f"{'路段':<10} {'流量':<10} {'容量':<10} {'时间(分)':<12} {'利用率(%)':<12} {'状态':<10}")
        print("-" * 70)
        
        overloaded_links = 0
        total_allocated = 0
        
        for link in sorted(self.links):
            flow = self.link_flow[link]
            if flow > 0.1:  # 只显示有流量的路段
                time = self.travel_time(link, flow) * 60  # 转换为分钟
                capacity = self.link_capacity[link]
                utilization = (flow / capacity) * 100
                
                status = "正常"
                if utilization > 100:
                    status = "⚠️超载"
                    overloaded_links += 1
                elif utilization > 90:
                    status = "接近饱和"
                
                link_str = f"{link[0]}->{link[1]}"
                print(f"{link_str:<10} {flow:<10.0f} {capacity:<10.0f} {time:<12.2f} {utilization:<12.1f} {status:<10}")
                total_allocated += flow
        
        # 计算总行程时间
        total_time = self.calculate_total_travel_time()
        total_demand = sum(self.od_demand.values())
        avg_time = total_time / total_demand if total_demand > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"总需求: {total_demand:.0f} 辆/小时")
        print(f"总分配流量: {total_allocated/2:.0f} 辆/小时 (双向计)")  # 除以2因为是双向
        print(f"超载路段数: {overloaded_links}")
        print(f"总行程时间: {total_time:.2f} 小时 = {total_time * 60:.2f} 分钟")
        print(f"平均行程时间: {avg_time * 60:.2f} 分钟/车辆")
        
        if overloaded_links > 0:
            print(f"\n⚠️ 警告：网络存在 {overloaded_links} 条超载路段！")
            print("建议：增加路段容量或减少需求量")

def main():
    """主函数"""
    print("交通分配计算软件")
    print("="*60)
    
    # 初始化网络
    network = TrafficNetwork('network.json', 'demand.json')

    print(f"\n网络信息：")
    print(f"  节点数: {len(network.nodes)}")
    print(f"  路段数: {len(network.links)}")
    print(f"  OD对数: {len(network.od_demand)}")
    print(f"  总需求: {sum(network.od_demand.values())} 辆/小时")

    # 检查网络容量
    total_capacity = sum(network.link_capacity.values()) / 2  # 除以2因为是双向
    total_demand = sum(network.od_demand.values())
    print(f"  总容量: {total_capacity:.0f} 辆/小时 (单向)")
    print(f"  容量/需求比: {total_capacity/total_demand:.2f}")

    if total_capacity < total_demand:
        print(f"\n⚠️ 警告：网络总容量不足以满足总需求！")
        print(f"  需求超出容量 {total_demand - total_capacity:.0f} 辆/小时")

    # 1. 全有全无分配
    print("\n\n" + "="*60)
    print("1. 全有全无分配 (All-or-Nothing)")
    print("="*60)
    network_aon = TrafficNetwork('network.json', 'demand.json')
    network_aon.link_flow = network_aon.all_or_nothing_assignment({link: 0.0 for link in network_aon.links})
    network_aon.print_results("全有全无分配")
    network_aon.visualize_network("全有全无分配结果", "all_or_nothing.png")

    # 2. 增量分配
    print("\n\n" + "="*60)
    print("2. 增量分配 (Incremental Assignment)")
    print("="*60)
    network_inc = TrafficNetwork('network.json', 'demand.json')
    network_inc.incremental_assignment(n_iterations=10)
    network_inc.print_results("增量分配")
    network_inc.visualize_network("增量分配结果 (10次迭代)", "incremental.png")

    # 3. Frank-Wolfe用户均衡
    print("\n\n" + "="*60)
    print("3. Frank-Wolfe用户均衡分配 (User Equilibrium)")
    print("="*60)
    network_fw = TrafficNetwork('network.json', 'demand.json')
    network_fw.frank_wolfe_assignment(max_iterations=50, tolerance=1e-4)
    network_fw.print_results("Frank-Wolfe用户均衡")
    network_fw.visualize_network("Frank-Wolfe用户均衡结果", "frank_wolfe.png")

    # 比较三种方法
    print("\n\n" + "="*60)
    print("三种方法比较")
    print("="*60)
    print(f"{'方法':<25} {'总行程时间(小时)':<20} {'平均行程时间(分钟)':<20}")
    print("-" * 65)

    total_demand = sum(network.od_demand.values())

    aon_total = network_aon.calculate_total_travel_time()
    aon_avg = (aon_total / total_demand * 60) if total_demand > 0 else 0
    print(f"{'全有全无':<25} {aon_total:<20.2f} {aon_avg:<20.2f}")

    inc_total = network_inc.calculate_total_travel_time()
    inc_avg = (inc_total / total_demand * 60) if total_demand > 0 else 0
    print(f"{'增量分配':<25} {inc_total:<20.2f} {inc_avg:<20.2f}")

    fw_total = network_fw.calculate_total_travel_time()
    fw_avg = (fw_total / total_demand * 60) if total_demand > 0 else 0
    print(f"{'Frank-Wolfe用户均衡':<25} {fw_total:<20.2f} {fw_avg:<20.2f}")

    print("\n分析：")
    print("- 全有全无分配不考虑拥堵，所有需求都走最短路径，可能导致某些路段过度拥挤")
    print("- 增量分配考虑了拥堵效应，逐步分配需求，结果更合理")
    print("- Frank-Wolfe用户均衡达到了用户均衡状态，所有被使用路径的行程时间相等")
    print("- 当网络容量不足时，所有算法都会产生超载路段")
    print("\n注意：当前网络需求超过容量，建议增加路段容量或优化网络结构")


if __name__ == "__main__":
    main()