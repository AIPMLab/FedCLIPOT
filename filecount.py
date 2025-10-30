import os

def count_files_in_subfolders(parent_dir):
    # 初始化一个列表来存储文件计数
    file_counts = []

    # 遍历父文件夹中的所有条目
    for entry in os.listdir(parent_dir):
        # 构建完整的文件路径
        full_path = os.path.join(parent_dir, entry)
        # 检查该路径是否为文件夹
        if os.path.isdir(full_path):
            # 如果是文件夹，统计其中的文件数量
            file_count = len([name for name in os.listdir(full_path) if os.path.isfile(os.path.join(full_path, name))])
            # 将文件计数添加到列表中
            file_counts.append(file_count)

    return file_counts

# 指定要遍历的父文件夹路径
parent_directory = 'D:/WU/New_Master/data/FL/ISIC2019/training/'  # 请替换为你的文件夹路径
# 调用函数并打印结果
file_counts_list = count_files_in_subfolders(parent_directory)
print(file_counts_list)