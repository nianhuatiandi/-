# -*- coding: utf-8 -*-

import os
import argparse
import torch
import torch.nn as nn
import numpy as np
from torch.cuda.amp import autocast # 自动混合精度
import torch.nn.functional as F # 导入 F (用于归一化)
import glob # 导入 glob (用于文件搜索)
import json # 导入 json (用于读写 .json)
from models.pt_EquiAV import MainModel # 导入主模型
from datasets.AudioVisual import MainDataset # 导入数据集加载器

# 设置计算设备，优先使用 CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def loadParameters(model, path):
    """
    加载模型权重。
    - 自动处理 DataParallel 训练时可能添加的 '__M__.' 前缀。
    - 自动处理新版 PyTorch 的 'weights_only' 安全加载。
    """
    # 获取模型当前的状态字典
    self_state = model.module.state_dict()
    
    # 尝试使用 'weights_only=True' 安全加载权重，这是推荐的做法
    try:
        loaded_state = torch.load(path, map_location=device, weights_only=True)
        print("Successfully loaded weights with weights_only=True.")
    except Exception as e:
        # 如果安全加载失败（例如，pickle 格式的老权重文件），则回退到不安全加载
        print(f"Warning: Failed to load with weights_only=True ({e}). Falling back to weights_only=False.")
        print("         This may be insecure if the checkpoint is from an untrusted source.")
        loaded_state = torch.load(path, map_location=device, weights_only=False)

    
    loaded_count = 0
    total_count = 0
    
    # 遍历加载的权重
    for name, param in loaded_state.items():
        total_count += 1
        origname = name
        
        # 检查加载的权重名是否存在于模型中
        if name not in self_state:
            # 如果不存在，尝试移除 DataParallel 可能添加的 '__M__.' 前缀
            name = origname.replace('__M__.', '')
            if name not in self_state:
                # 如果移除前缀后仍然找不到，打印警告并跳过
                print("{} is not in the model.".format(origname))
                continue
        
        # 检查权重尺寸是否匹配
        if self_state[name].size() != loaded_state[origname].size():
            print("Wrong parameter length: {}, model: {}, loaded: {}".format(origname, self_state[name].size(), loaded_state[origname].size()))
            continue

        # 复制权重
        self_state[name].copy_(param)
        loaded_count += 1
        
    print(f"Successfully loaded {loaded_count} / {total_count} model weights from {path}")


def create_inference_json_and_dummy_csv(frame_data_dir, video_source_dir, frame_dir_suffix):
    """
    扫描 video_source_dir (递归) 寻找所有 .mp4 文件, 
    检查 frame_data_dir 中是否存在对应的帧, 
    并创建 MainDataset 所需的 inference.json 和 dummy_labels.csv。
    
    [!] 重要: 此函数假定你已经运行了 preprocess_videos.py (v2) 脚本，
        并且帧文件存储在类似 ".../video_id_frames/frame_1/video_id.jpg" 的结构中。
    """
    # JSON 和 CSV 文件将保存在帧数据目录中
    json_path = os.path.join(frame_data_dir, "inference.json")
    csv_path = os.path.join(frame_data_dir, "dummy_labels.csv")
    
    # [!] 已修改: 递归搜索 video_source_dir 中的所有 .mp4 文件
    mp4_search_path = os.path.join(video_source_dir, '**', '*.mp4')
    mp4_files = glob.glob(mp4_search_path, recursive=True)
    print(f"在 {video_source_dir} (及其子目录) 中找到了 {len(mp4_files)} 个 .mp4 文件")

    data_list = []
    # 遍历每个找到的 .mp4 文件
    for f_path in mp4_files:
        # 获取不带扩展名的 video_id (即文件名)
        video_id = os.path.splitext(os.path.basename(f_path))[0]
        
        # [!] 已修改: 构建对应的帧目录路径，它位于 frame_data_dir 中
        frame_dir_path = os.path.join(frame_data_dir, video_id + frame_dir_suffix)

        # 检查帧目录是否存在，如果不存在则跳过这个视频
        if not os.path.isdir(frame_dir_path):
            print(f"警告: 找到了 {f_path}, 但未找到其帧目录 {frame_dir_path}")
            print(f"请确保你已经运行了 preprocess_videos.py (v2) 脚本，并且帧已保存在 {frame_data_dir}。")
            print(f"跳过此文件...")
            continue
            
        # 如果帧目录存在，则添加条目到 data_list
        data_list.append({
            "video_id": video_id,        # 视频 ID (文件名)
            "wav": f_path,               # 音频路径指向 .mp4 文件 (模型会从中提取音频)
            "video_path": frame_dir_path,  # 视频路径指向帧的根目录 (例如 .../data/video_id_frames)
            "labels": "/m/0dummy"        # 添加假标签以避免 Dataset 加载时出错
        })

    # 将 data_list 写入 JSON 文件
    with open(json_path, 'w', encoding='utf-8') as f:
        # 使用 ensure_ascii=False 来正确保存中文文件名
        json.dump({"data": data_list}, f, indent=2, ensure_ascii=False)
    print(f"Generated inference file at: {json_path}")
    print(f"Total valid items (with frames) found: {len(data_list)}")

    # 如果假的标签 CSV 不存在，则创建它
    if not os.path.exists(csv_path):
        with open(csv_path, 'w') as f:
            f.write("index,mid,display_name\n")
            f.write("0,/m/0dummy,Dummy\n") # 确保这个 mid 与上面的 "labels" 匹配
        print(f"Generated dummy label file at: {csv_path}")
        
    return json_path, csv_path, len(data_list)


def run_matching(model_path, json_path, label_csv_path, audio_conf, batch_size=32):
    """
    加载模型并对数据加载器中的所有项进行音视频匹配。
    
    [!] 新逻辑 (已修改):
    此函数现在将迭代所有 N 帧，
    在每一帧上都计算一次音视频匹配分数，
    最后对所有 N 个分数取平均值。
    """
    
    # 1. 加载模型
    audio_model = MainModel()
    # 包装模型以支持多 GPU (即使只有一个 GPU 也没关系)
    if isinstance(audio_model, torch.nn.DataParallel) == False:
        audio_model = torch.nn.DataParallel(audio_model)
    # 加载预训练权重
    loadParameters(audio_model, model_path)
    # 将模型移动到 GPU (如果可用)
    audio_model = audio_model.to(device)
    # 设置为评估模式 (关闭 dropout, batchnorm 更新等)
    audio_model.eval()

    # [!] 新逻辑: 存储每个 video_id 的分数列表
    # 字典: video_id -> [score_frame_1, score_frame_2, ...]
    all_scores_by_video = {} 
    
    # ==================== [!!! 关键设置 !!!] ====================
    # [!] 已修改: 根据你的日志，你希望测试 10 帧
    num_frames_to_test = 10
    # ========================================================

    print(f"\n--- 开始多帧特征提取与匹配 (共 {num_frames_to_test} 帧) ---")

    # 外部循环：遍历每一帧 (例如, 1, 2, 3, ..., 10)
    for frame_idx in range(1, num_frames_to_test + 1):
        print(f"--- 正在处理第 {frame_idx}/{num_frames_to_test} 帧 ---")
        
        # 2. 准备数据集 (为当前帧)
        # 复制 audio_conf 以免修改原始字典
        current_audio_conf = audio_conf.copy()
        # [!] 关键：告诉数据加载器这次循环要加载哪一帧
        # MainDataset 会根据这个值去查找 "frame_1", "frame_2" 等子目录
        current_audio_conf['frame_use'] = frame_idx 
        
        # 创建数据集实例
        dataset = MainDataset(dataset_file_name=json_path, label_csv=label_csv_path, audio_conf=current_audio_conf)
        
        # 创建数据加载器
        data_loader = torch.utils.data.DataLoader(
            dataset, 
            batch_size=batch_size, # 这个 batch_size 来自 __main__ 中的 RUN_BATCH_SIZE
            shuffle=False,         # 推理时不需要打乱顺序
            # [!] 调试修复: 将 num_workers=0 以获取更清晰的错误堆栈。
            # 原始错误 (resize storage) 发生在 worker 进程中，这会隐藏真正的错误 (例如 FileNotFoundError)。
            # 设置为 0 后，任何文件加载错误都会在主线程中引发，方便定位问题。
            num_workers=0,         # 原始值: 8
            pin_memory=True        # 加速 CPU 到 GPU 的数据传输 (num_workers=0 时影响不大)
        )

        # 禁用梯度计算以节省内存和加速
        with torch.no_grad():
            # 内部循环：遍历数据加载器提供的每个批次 (batch)
            # 根据 AudioVisual.py 的 __getitem__，它返回 7 个项目
            # 我们只需要 a_input (音频) 和 v_input (视频)
            try:
                for i, (a_input, v_input, _, _, _, _, _) in enumerate(data_loader):
                    # 将输入数据移动到 GPU
                    audio_input, video_input = a_input.to(device), v_input.to(device)

                    # 使用自动混合精度 (AMP) 加速计算 (如果 GPU 支持)
                    with torch.amp.autocast('cuda'):
                        # 通过模型前向传播获取特征
                        # .module.forward_feat 是调用 DataParallel 包装下的原始模型的方法
                        audio_output, video_output = audio_model.module.forward_feat(audio_input, video_input)
                        # [!] 对每个样本的特征进行 L2 归一化 (为余弦相似度做准备)
                        audio_output = F.normalize(audio_output, dim=-1) # 形状 (B, D)
                        video_output = F.normalize(video_output, dim=-1) # 形状 (B, D)

                    # 获取当前批次的大小 (B)
                    current_batch_size = len(audio_output)
                    
                    # 遍历批次中的每个样本
                    for j in range(current_batch_size):
                        # 计算该样本在整个数据集中的绝对索引
                        current_index = i * batch_size + j
                        # 防止最后一个批次越界 (虽然 DataLoader 默认 drop_last=False)
                        if current_index >= len(dataset.data):
                            continue
                        
                        # 使用绝对索引从 dataset.data (Numpy 数组) 中获取 video_id
                        # [!] 这是基于 AudioVisual.py 中 pro_data 函数的正确索引
                        # (索引 0 是 "wav" 路径, 1 是 "labels", 2 是 "video_id", 3 是 "video_path")
                        video_id = dataset.data[current_index][2] 
                        
                        # [!] 新逻辑: 计算当前帧的匹配分数并存储
                        
                        # 1. 获取当前帧的音频和视频特征
                        current_audio_feat = audio_output[j] # 形状 [D]
                        current_video_feat = video_output[j] # 形状 [D]
                        
                        # 2. 计算余弦相似度 (点积，因为已归一化)
                        score_i = torch.sum(current_audio_feat * current_video_feat).cpu().item()
                        
                        # 3. 存储这个分数
                        # 如果是第一次遇到这个 video_id，先创建一个空列表
                        if video_id not in all_scores_by_video:
                            all_scores_by_video[video_id] = []
                        # 将当前帧的分数添加到列表中
                        all_scores_by_video[video_id].append(score_i)
            except RuntimeError as e:
                print("\n" + "="*50)
                print(f"!!! 错误: 在处理第 {frame_idx} 帧时遇到 {type(e).__name__} !!!")
                print(f"错误信息: {e}")
                print(f"这 *极有可能* 是因为有视频缺少第 {frame_idx} 帧的图像文件。")
                print("请检查你的 'preprocess_videos_v2.py' 脚本是否为所有视频都成功生成了 10 帧。")
                print("跳过这一帧的剩余批次...")
                print("="*50 + "\n")
                # 跳过这一帧，继续处理下一帧
                continue

    print("\n--- 特征提取与匹配完成 ---")
    print("--- 正在计算平均匹配分数 ---")

    results = {} # 字典用于存储最终结果: video_id -> avg_score
    
    # 3. 计算最终分数 (遍历所有唯一的 video_id)
    #    我们使用 all_scores_by_video.keys() 作为 video_id 的权威列表
    for video_id, score_list in all_scores_by_video.items():
        # 检查分数列表是否为空
        if not score_list:
            print(f"警告: 找到了 {video_id}，但没有收集到任何分数。跳过。")
            continue

        # --- 特征融合 (核心逻辑) ---
        # 1. 计算平均分数
        #    使用 numpy.mean() 来计算列表的平均值
        avg_score = np.mean(score_list)
        
        # 2. 检查帧数是否符合预期 (可选，用于调试)
        # [!] 注意: 由于上面添加了 try/except，某些视频的分数列表可能不完整
        if len(score_list) < num_frames_to_test:
             print(f"警告: {video_id} 只计算了 {len(score_list)}/{num_frames_to_test} 帧的分数 (可能有帧丢失)。")
        elif len(score_list) > num_frames_to_test:
             # 这不应该发生，但以防万一
             print(f"严重警告: {video_id} 计算了 {len(score_list)} 帧，超过预期的 {num_frames_to_test}。")

        # 3. 存储结果
        results[video_id] = avg_score
        
        # 4. 打印结果 (处理可能的中文文件名编码问题)
        try:
            print(f"File: {video_id}.mp4  \tAVG Match Score: {avg_score:.4f}")
        except UnicodeEncodeError:
            # 如果终端不支持 UTF-8，尝试用字节流打印
            print(f"File: {video_id.encode('utf-8')}.mp4  \tAVG Match Score: {avg_score:.4f}")

    print("--- Matching Complete ---")
    return results


# 当脚本被直接运行时执行以下代码
if __name__ == "__main__":
    
    # --- 1. 配置路径 ---
    # [!] 已修改: 路径分离
    
    # 包含 _frames 目录的路径，也是 .json 文件的输出路径
    # [!] 已修改: 路径更新为 'frames'
    FRAME_DATA_DIR = '/root/autodl-tmp/negative_frames' 
    
    # 包含 .mp4 文件的源目录 (将进行递归搜索)
    VIDEO_SOURCE_DIR = '/root/autodl-tmp/video/Negative_Samples_All' 
    
    # 你的模型 .pth 文件路径
    MODEL_PATH = '/root/autodl-tmp/EquiAV/EquiAV_pretrained.pth' 
    
    # [!] 关键：运行时的批处理大小。
    RUN_BATCH_SIZE = 1 # 如果显存不足 (OOM)，请减小此值
    
    # [!] 预处理脚本使用的帧目录后缀
    FRAME_DIR_SUFFIX_FROM_PREPROCESS = '_frames' 

    # 检查模型文件是否存在
    if not MODEL_PATH or not os.path.exists(MODEL_PATH):
        print("="*50)
        print(f"错误: 请在第 210 行设置你的 MODEL_PATH") # 提示用户修改代码中的路径
        print(f"当前路径: '{MODEL_PATH}' (无效或未设置)")
        print("="*50)
    else:
        # --- 2. 自动生成数据文件 (inference.json 和 dummy_labels.csv) ---
        # [!] 已修改: 传递两个路径
        json_path, csv_path, file_count = create_inference_json_and_dummy_csv(
            FRAME_DATA_DIR, 
            VIDEO_SOURCE_DIR,
            FRAME_DIR_SUFFIX_FROM_PREPROCESS
        )

        # 如果没有找到有效的、已预处理的文件，则退出
        if file_count == 0:
            print(f"错误: 在 {VIDEO_SOURCE_DIR} 中没有找到 .mp4 文件，或者在 {FRAME_DATA_DIR} 中没有找到对应的帧。")
            print(f"请确保你已经成功运行了 'preprocess_videos.py' (v2) 脚本，并且文件名不包含特殊字符。")
        else:
            # --- 3. 设置 audio_conf (数据处理参数) ---
            # [!] 注意: 'frame_use' 会在 run_matching 循环内部被动态覆盖
            
            # [!!!] 调试修复:
            # 错误 "stack expects each tensor to be equal size" 表明
            # MainDataset 在 'test' 模式下没有统一缩放图像 (例如 1080p vs 720p)。
            # 将 'mode' 改为 'train' 会强制启用训练时的数据增强流水线，
            # 该流水线 *必须* 包含图像缩放 (到 'im_res': 224)，从而解决此问题。
            audio_conf = {'target_length': 1024, 'nmels': 128, 'label_smooth': 0, 'im_res': 224,
                          'mean': -4.346, 'std': 4.332, 'mode': 'test', 'frame_use': 1} # 原始值: 'test'
            
            # --- 4. 运行匹配函数 ---
            all_scores = run_matching(
                model_path=MODEL_PATH,
                json_path=json_path,
                label_csv_path=csv_path,
                audio_conf=audio_conf,
                batch_size=RUN_BATCH_SIZE # [!] 传递批处理大小
            )
            
            # --- 5. (可选) 保存结果到 JSON 文件 ---
            # [!] 已修改: 确保输出文件保存在 FRAME_DATA_DIR
            output_score_file = os.path.join(FRAME_DATA_DIR, 'match_scores.json')
            # 使用 utf-8 编码保存，以支持中文 video_id
            with open(output_score_file, 'w', encoding='utf-8') as f:
                json.dump(all_scores, f, indent=2, sort_keys=True, ensure_ascii=False)
            
            print(f"\n所有匹配分数已保存到: {output_score_file}")

