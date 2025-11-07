import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics
import os

# --- 1. 配置 ---

# [!] 请确保路径正确
NEG_JSON_PATH = '/root/autodl-tmp/negative_frames/match_scores.json'
POS_JSON_PATH = '/root/autodl-tmp/frames/match_scores.json'

OUTPUT_IMAGE_PATH = '/root/autodl-tmp/score_distribution.png'

# -----------------

def load_scores_from_json(json_path):
    """
    加载 JSON 文件并返回分数值的列表。
    JSON 文件格式假定为: {"video_id_1": score1, "video_id_2": score2, ...}
    """
    if not os.path.exists(json_path):
        print(f"错误: 文件未找到! {json_path}")
        return None
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 提取字典中的所有分数值
        scores = list(data.values())
        print(f"成功加载 {len(scores)} 个分数，来自: {json_path}")
        return scores
    except Exception as e:
        print(f"加载 {json_path} 时出错: {e}")
        return None

def find_optimal_threshold(pos_scores, neg_scores):
    """
    使用 ROC 曲线找到最佳阈值 (最大化 TPR - FPR)。
    """
    # 将正负样本的分数合并
    all_scores = np.array(pos_scores + neg_scores)
    
    # 创建对应的标签 (1 = 正样本, 0 = 负样本)
    y_true = np.array([1] * len(pos_scores) + [0] * len(neg_scores))
    
    # 计算 ROC 曲线
    # fpr: False Positive Rate
    # tpr: True Positive Rate
    fpr, tpr, thresholds = metrics.roc_curve(y_true, all_scores, pos_label=1)
    
    # 计算 AUC (Area Under Curve)
    roc_auc = metrics.auc(fpr, tpr)
    print(f"\nROC AUC (模型区分度): {roc_auc:.4f}")
    
    # 找到最佳阈值：最大化 (tpr - fpr)
    # 这是 Youden's J statistic
    best_threshold_index = np.argmax(tpr - fpr)
    best_threshold = thresholds[best_threshold_index]
    
    print(f"最佳阈值 (最大化 TPR-FPR): {best_threshold:.4f}")
    print(f"  在此阈值下:")
    print(f"  - 真阳性率 (TPR): {tpr[best_threshold_index]:.4f} (正样本被正确识别的比例)")
    print(f"  - 假阳性率 (FPR): {fpr[best_threshold_index]:.4f} (负样本被错误识别的比例)")
    
    return best_threshold, roc_auc

def plot_score_distribution(pos_scores, neg_scores, optimal_threshold, roc_auc):
    """
    [!] 已修改:
    绘制正负样本分数的直方图 (Histogram) 并使用英文标签。
    """
    plt.figure(figsize=(12, 7))
    
    # 定义直方图的边界和分箱数量
    # 找到所有分数的最小值和最大值来确定 x 轴范围
    all_scores = pos_scores + neg_scores
    min_score = min(all_scores)
    max_score = max(all_scores)
    bins = np.linspace(min_score, max_score, 50) # 50 个分箱

    # 1. 绘制负样本分数直方图
    plt.hist(neg_scores, bins=bins, alpha=0.7, label='Negative Samples', color='blue', density=True)
    
    # 2. 绘制正样本分数直方图
    plt.hist(pos_scores, bins=bins, alpha=0.7, label='Positive Samples', color='green', density=True)
    
    # 3. 绘制最佳阈值线
    plt.axvline(x=optimal_threshold, color='red', linestyle='--', 
                label=f'Optimal Threshold = {optimal_threshold:.4f}')
    
    # 4. 美化图表 (使用英文)
    plt.xlabel('Match Score')
    plt.ylabel('Density') # Y 轴使用密度 (Density) 而不是原始计数 (Count)
    plt.title(f'Score Distribution (AUC = {roc_auc:.4f})')
    plt.legend(loc='best')
    plt.grid(axis='y', linestyle=':', alpha=0.7)
    
    # 5. 保存图表
    plt.savefig(OUTPUT_IMAGE_PATH)
    print(f"\n图表已保存到: {OUTPUT_IMAGE_PATH}")
    
    # 6. (可选) 显示图表
    # 在 AutoDL 等服务器上运行时，你可能需要注释掉下面这行
    # plt.show()

def main():
    print("--- 开始分析匹配分数 ---")
    
    # 加载分数
    neg_scores = load_scores_from_json(NEG_JSON_PATH)
    pos_scores = load_scores_from_json(POS_JSON_PATH)
    
    if neg_scores is None or pos_scores is None:
        print("错误: 无法加载一个或两个 JSON 文件。正在退出。")
        return

    if not neg_scores or not pos_scores:
        print("错误: 一个或两个分数列表为空。正在退出。")
        return

    # 找到最佳阈值
    optimal_threshold, roc_auc = find_optimal_threshold(pos_scores, neg_scores)
    
    # 绘制图表
    plot_score_distribution(pos_scores, neg_scores, optimal_threshold, roc_auc)
    
    print("--- 分析完成 ---")

if __name__ == "__main__":
    main()

