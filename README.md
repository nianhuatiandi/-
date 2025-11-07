# EquiAV 项目

(请在这里添加一两句关于你项目的简短描述)

## 🚀 快速开始

### 1. 克隆仓库

首先，克隆本仓库并进入文件夹：

```bash
# 将仓库克隆到本地一个名为 "EquiAV" 的文件夹中
git clone [https://github.com/nianhuatiandi/-.git](https://github.com/nianhuatiandi/-.git) EquiAV

# 进入文件夹
cd EquiAV
2. (推荐) 安装依赖
(假设你有一个 requirements.txt 文件)

Bash

# 建议创建一个新的 conda 环境
# conda create -n equiav python=3.9
# conda activate equiav

pip install -r requirements.txt
3. 下载预训练模型
你需要下载两个预训练模型权重。

MAE 预训练模型:

Bash

# 创建目标文件夹
mkdir -p pretrained_weights

# 下载并放置
wget [https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth](https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth) -O ./pretrained_weights/mae_pretrain_vit_base.pth
EquiAV 预训练模型:

Bash

# 从 Google Drive 下载 (此命令会尝试自动处理确认)
wget --load-cookies /tmp/cookies.txt "[https://docs.google.com/uc?export=download&confirm=$(wget](https://docs.google.com/uc?export=download&confirm=$(wget) --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate '[https://docs.google.com/uc?export=download&id=1QCvBcu-CAXFLKqfk0G7niO2JO5kf74K6](https://docs.google.com/uc?export=download&id=1QCvBcu-CAXFLKqfk0G7niO2JO5kf74K6)' -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=1QCvBcu-CAXFLKqfk0G7niO2JO5kf74K6" -O EquiAV_pretrained.pth && rm -rf /tmp/cookies.txt
4. 准备数据
创建 data 文件夹，并将你准备好的 MP4 视频文件放入其中。

Bash

mkdir -p data

# 示例:
# cp /path/to/your_video_1.mp4 ./data/
# cp /path/to/your_video_2.mp4 ./data/
5. 运行项目
