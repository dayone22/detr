import json
import matplotlib.pyplot as plt
import os

def plot_manga_detailed_metrics(log_path, output_image='AAA_output/detailed_loss_analysis.png'):
    # 扩展存储结构，增加 Contrastive Loss 字段
    metrics = {
        'epoch': [],
        'train_total_loss': [], 'test_total_loss': [],
        'train_class_error': [], 'test_class_error': [],
        'train_bbox_loss': [], 'test_bbox_loss': [],
        'train_giou_loss': [], 'test_giou_loss': [],
        'train_rel_speaker': [], 'test_rel_speaker': [],
        'train_rel_cluster': [], 'test_rel_cluster': [],
        'train_contrastive': [], 'test_contrastive': [] # <--- 新增
    }

    if not os.path.exists(log_path):
        print(f"Error: {log_path} 不存在")
        return

    # 1. 解析字段
    with open(log_path, 'r') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if 'epoch' in data:
                    metrics['epoch'].append(data['epoch'])
                    # 基础损失
                    metrics['train_total_loss'].append(data.get('train_loss', 0))
                    metrics['test_total_loss'].append(data.get('test_loss', 0))
                    metrics['train_class_error'].append(data.get('train_class_error_unscaled', 0))
                    metrics['test_class_error'].append(data.get('test_class_error_unscaled', 0))
                    
                    # 边框损失
                    metrics['train_bbox_loss'].append(data.get('train_loss_bbox_unscaled', 0))
                    metrics['test_bbox_loss'].append(data.get('test_loss_bbox_unscaled', 0))
                    metrics['train_giou_loss'].append(data.get('train_loss_giou_unscaled', 0))
                    metrics['test_giou_loss'].append(data.get('test_loss_giou_unscaled', 0))
                    
                    # 细分关联损失 (Speaker vs Cluster)
                    metrics['train_rel_speaker'].append(data.get('train_loss_rel_speaker_unscaled', 0))
                    metrics['test_rel_speaker'].append(data.get('test_loss_rel_speaker_unscaled', 0))
                    metrics['train_rel_cluster'].append(data.get('train_loss_rel_cluster_unscaled', 0))
                    metrics['test_rel_cluster'].append(data.get('test_loss_rel_cluster_unscaled', 0))

                    # 核心新增：对比损失 (SupCon)
                    metrics['train_contrastive'].append(data.get('train_loss_contrastive_unscaled', 0))
                    metrics['test_contrastive'].append(data.get('test_loss_contrastive_unscaled', 0))
            except: continue

    # 2. 设置 2x4 画布 (增加一个位置给 Contrastive Loss)
    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    fig.suptitle('Manga-DETR: Multi-Task Learning Analysis (with Contrastive Loss)', fontsize=22, y=0.97)

    # 绘图配置列表: (标题, 训练键, 测试键, 颜色)
    plot_configs = [
        ('Total Combined Loss', 'train_total_loss', 'test_total_loss', 'tab:purple'),
        ('Classification Error (%)', 'train_class_error', 'test_class_error', 'tab:red'),
        ('BBox L1 Regression', 'train_bbox_loss', 'test_bbox_loss', 'tab:orange'),
        ('GIoU Localization Loss', 'train_giou_loss', 'test_giou_loss', 'tab:brown'),
        ('Speaker Association (BCE)', 'train_rel_speaker', 'test_rel_speaker', 'tab:blue'),
        ('Cluster Matching (BCE)', 'train_rel_cluster', 'test_rel_cluster', 'tab:green'),
        ('Character Embedding (SupCon)', 'train_contrastive', 'test_contrastive', 'deeppink'), # <--- 重点高亮颜色
    ]

    for i, (title, tr_key, te_key, col) in enumerate(plot_configs):
        row, col_idx = i // 4, i % 4
        ax = axes[row, col_idx]
        
        # 绘制训练曲线 (实线+圆点)
        ax.plot(metrics['epoch'], metrics[tr_key], label='Train', color=col, 
                marker='o', markersize=5, linewidth=2)
        # 绘制测试曲线 (虚线+X点)
        ax.plot(metrics['epoch'], metrics[te_key], label='Test', color=col, 
                linestyle='--', marker='x', markersize=5, alpha=0.7)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(frameon=True, fontsize=10)

    # 最后一个子图如果是空的，隐藏它
    if len(plot_configs) < 8:
        axes[1, 3].axis('off')
        # 可以在空位置加点有用的文本提示
        axes[1, 3].text(0.5, 0.5, "Monitor 'SupCon' to\nensure character\nembeddings separate.", 
                        ha='center', va='center', fontsize=12, style='italic', color='gray')

    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    
    os.makedirs(os.path.dirname(output_image), exist_ok=True)
    plt.savefig(output_image, dpi=250)
    plt.close()
    print(f"对比分析图表已成功更新并生成: {output_image}")

if __name__ == "__main__":
    plot_manga_detailed_metrics('AAA_output/log.txt')