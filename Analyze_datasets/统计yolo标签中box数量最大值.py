from pathlib import Path


def find_max_box_count(label_dir):
    """
    递归统计 YOLO 标签目录下每个 txt 中的 box 数量，
    返回并打印最大 box 数及其对应文件路径。

    :param label_dir: YOLO 标签文件夹路径
    :return: (max_count, max_path)；无有效 txt 时返回 (0, None)
    """
    max_count = 0
    max_path = None

    for txt_path in Path(label_dir).rglob('*.txt'):
        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                count = sum(1 for line in f if line.strip())
        except Exception as e:
            print(f"读取失败: {txt_path} -> {e}")
            continue

        if count > max_count:
            max_count = count
            max_path = str(txt_path)

    print(f"最大 box 数量: {max_count}")
    print(f"对应 txt 路径: {max_path}")
    return max_count, max_path


if __name__ == '__main__':
    # 修改为你的 YOLO 标签目录
    label_folder = r'/path/to/labels'
    find_max_box_count(label_folder)
