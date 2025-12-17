import json
import math
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np


class TrafficAssignment:
    def __init__(self, network_path, demand_path):
        # 初始化数据
        self.network_path = network_path
        self.demand_path = demand_path
        self.nodes = {}  # 节点坐标
        self.links = []  # 路段信息
        self.link_length = {}  # 路段长度
        self.free_flow_time = {}  # 自由流行程时间
        self.link_capacity = {}  # 路段通行能力
        self.od_demand = {}  # OD需求
        self.road_graph = None  # 路网图
        self.link_flow = {}  # 路段流量

        # 初始化时加载数据
        self._load_network()
        self._load_demand()
        self._build_graph()

    def _load_network(self):
        """加载并解析路网JSON"""
        with open(self.network_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 解析节点
        node_names = data["links"]["name"]
        node_x = data["links"]["x"]
        node_y = data["links"]["y"]
        for name, x, y in zip(node_names, node_x, node_y):
            self.nodes[name] = (x, y)

        # 解析路段
        link_between = data["links"]["between"]
        link_cap = data["links"]["capacity"]
        link_speed = data["links"]["speedmax"]
        for idx, link in enumerate(link_between):
            start = link[0]
            end = link[1]
            cap = link_cap[idx]
            speed = link_speed[idx]
            self.links.append((start, end))
            self.link_capacity[(start, end)] = cap
            self.link_capacity[(end, start)] = cap  # 双向通行能力一致

            # 计算路段长度
            x1, y1 = self.nodes[start]
            x2, y2 = self.nodes[end]
            length = math.hypot(x2 - x1, y2 - y1)
            self.link_length[(start, end)] = length
            self.link_length[(end, start)] = length

            # 计算自由流行程时间 t0 = 长度/限速
            t0 = length / speed
            self.free_flow_time[(start, end)] = t0
            self.free_flow_time[(end, start)] = t0

    def _load_demand(self):
        """加载并解析需求JSON"""
        with open(self.demand_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        origins = data["from"]
        destinations = data["to"]
        amounts = data["amount"]
        for o, d, amt in zip(origins, destinations, amounts):
            self.od_demand[(o, d)] = amt

    def _build_graph(self):
        """构建NetworkX路网图"""
        self.road_graph = nx.Graph()
        # 添加节点
        for node, (x, y) in self.nodes.items():
            self.road_graph.add_node(node, pos=(x, y))
        # 添加路段及属性
        for (start, end) in self.links:
            self.road_graph.add_edge(
                start, end,
                length=self.link_length[(start, end)],
                free_flow_time=self.free_flow_time[(start, end)],
                capacity=self.link_capacity[(start, end)]
            )
        # 初始化路段流量为0
        for (s, e) in self.links:
            self.link_flow[(s, e)] = 0
            self.link_flow[(e, s)] = 0

    def _get_link_time(self, link, flow=None):
        """计算路段行程时间（考虑拥堵）"""
        if flow is None:
            flow = self.link_flow.get(link, 0)
        t0 = self.free_flow_time[link]
        cap = self.link_capacity[link]
        return t0 * (1 + (flow / cap)) ** 2

    def all_or_nothing_assignment(self):
        """全有全无分配算法"""
        # 重置流量
        for link in self.link_flow.keys():
            self.link_flow[link] = 0

        # 遍历每个OD对
        for (o, d), demand in self.od_demand.items():
            if o == d:
                continue
            # 计算自由流最短路径
            shortest_path = nx.shortest_path(
                self.road_graph,
                source=o,
                target=d,
                weight="free_flow_time"
            )
            # 加载流量到路径路段
            for i in range(len(shortest_path) - 1):
                s = shortest_path[i]
                e = shortest_path[i + 1]
                self.link_flow[(s, e)] += demand
                self.link_flow[(e, s)] += demand  # 双向路段流量叠加

    def incremental_assignment(self, steps=10):
        """增量分配算法"""
        # 重置流量
        for link in self.link_flow.keys():
            self.link_flow[link] = 0

        # 拆分需求为若干增量
        demand_increment = {}
        for (o, d), total in self.od_demand.items():
            demand_increment[(o, d)] = total / steps

        # 迭代加载增量
        for _ in range(steps):
            # 动态更新路段权重为当前行程时间
            edge_weights = {}
            for (s, e) in self.links:
                edge_weights[(s, e)] = self._get_link_time((s, e))
                edge_weights[(e, s)] = self._get_link_time((e, s))
            nx.set_edge_attributes(self.road_graph, edge_weights, "current_time")

            # 加载当前增量
            for (o, d), inc in demand_increment.items():
                if o == d:
                    continue
                shortest_path = nx.shortest_path(
                    self.road_graph,
                    source=o,
                    target=d,
                    weight="current_time"
                )
                for i in range(len(shortest_path) - 1):
                    s = shortest_path[i]
                    e = shortest_path[i + 1]
                    self.link_flow[(s, e)] += inc
                    self.link_flow[(e, s)] += inc

    def calculate_total_travel_time(self):
        """计算路网总出行时间"""
        total_time = 0
        for (s, e), flow in self.link_flow.items():
            if flow <= 0:
                continue
            link_time = self._get_link_time((s, e), flow)
            total_time += flow * link_time
        return total_time

    def visualize_result(self, title="交通分配结果"):
        """可视化路网及路段流量"""
        pos = nx.get_node_attributes(self.road_graph, "pos")
        plt.figure(figsize=(10, 8))

        # 绘制路网
        nx.draw_networkx_nodes(self.road_graph, pos, node_size=500, node_color="skyblue")
        nx.draw_networkx_labels(self.road_graph, pos, font_size=12)
        nx.draw_networkx_edges(self.road_graph, pos, width=2, edge_color="gray")

        # 标注路段流量
        edge_labels = {}
        for (s, e) in self.links:
            flow = round(self.link_flow[(s, e)], 0)
            edge_labels[(s, e)] = f"{flow}"
        nx.draw_networkx_edge_labels(self.road_graph, pos, edge_labels, font_size=10)

        plt.title(title, fontsize=14)
        plt.axis("equal")
        plt.show()

    def print_result(self):
        """打印分配结果"""
        print("=== 路段流量结果 ===")
        for (s, e), flow in sorted(self.link_flow.items()):
            if s < e:  # 避免双向重复打印
                print(f"路段{s}-{e}: {flow:.0f} 辆/小时")
        print(f"\n路网总出行时间: {self.calculate_total_travel_time():.2f} 小时")


if __name__ == "__main__":
    # 初始化交通分配实例
    ta = TrafficAssignment("./network.json", "./demand.json")

    # 1. 全有全无分配
    print("===== 全有全无分配结果 =====")
    ta.all_or_nothing_assignment()
    ta.print_result()
    ta.visualize_result("全有全无分配结果")

    # 2. 增量分配
    print("\n===== 增量分配结果（10步）=====")
    ta.incremental_assignment(steps=10)
    ta.print_result()
    ta.visualize_result("增量分配结果（10步）")