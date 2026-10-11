import habitat
from collections import Counter
import time

def analyze_hm3d_train_dataset():
    # 你的本地数据集绝对路径 (指向全局入口文件)
    dataset_path = "/home/imf/cgy/habitat/habitat-lab/data/datasets/objectnav/hm3d/v2/val/val.json.gz"
    
    print(f"正在从 {dataset_path} 加载数据集...")
    print("注意：训练集包含数百万数据，加载所有 content 碎片可能需要 1~3 分钟和大概 10GB 以上的内存，请耐心等待。")
    start_time = time.time()

    # 1. 获取默认的 ObjectNav 配置，并覆盖 data_path
    config = habitat.get_config("benchmark/nav/objectnav/objectnav_hm3d.yaml")
    with habitat.config.read_write(config):
        config.habitat.dataset.data_path = dataset_path

    # 2. 调用 API 构建数据集对象
    dataset = habitat.make_dataset(
        id_dataset=config.habitat.dataset.type, 
        config=config.habitat.dataset
    )
    
    load_time = time.time() - start_time
    print(f"\n✅ 加载完成！耗时: {load_time:.2f} 秒")

    # 3. 统计总数
    episodes = dataset.episodes
    total_episodes = len(episodes)
    print(f"\n{'='*40}")
    print(f"🎯 总 Episode 数量: {total_episodes:,} 个")
    
    # 4. 统计场景数量 (根据 scene_id 去重)
    unique_scenes = set([ep.scene_id for ep in episodes])
    print(f"🏠 覆盖的独立场景数: {len(unique_scenes)} 个")

    # 5. 统计类别分布
    category_counter = Counter()
    for ep in episodes:
        # 在 ObjectNav 中，目标类别通常存储在 object_category 属性中
        category_counter[ep.object_category] += 1

    print("\n📊 目标类别分布:")
    print("-" * 20)
    # 按数量从大到小排序打印
    for category, count in category_counter.most_common():
        percentage = (count / total_episodes) * 100
        print(f"  {category.ljust(15)}: {count:,} 个 ({percentage:.2f}%)")
    print(f"{'='*40}")

if __name__ == "__main__":
    analyze_hm3d_train_dataset()