#!/usr/bin/env python3
"""
Manga109 数据集预处理脚本（适配DETR，按漫画分文件夹+标注放annotations）
最终结构：
输出文件夹/
├─ train2017/
│  ├─ 漫画名1/
│  │  └─ 001.jpg、002.jpg...
│  └─ 漫画名2/
├─ val2017/
│  └─ 漫画名3/
├─ test2017/
└─ annotations/
   ├─ instances_train2017.json
   ├─ instances_val2017.json
   └─ instances_test2017.json
"""
import argparse
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from tqdm import tqdm

class Manga109ToCOCO:
    def __init__(self, data_folder, output_folder=None, extract_categories=None, src_images=None, src_annotations=None):
        self.data_folder = data_folder
        self.output_folder = output_folder or data_folder
        self.extract_categories = extract_categories or ['body', 'text']
        
        # 原文件路径
        self.annotations_folder = src_annotations or os.path.join(data_folder, 'Manga109_released', 'annotations')
        self.src_images_folder = src_images or os.path.join(data_folder, 'Manga109_released', 'images')
        
        # 新增：输出结构（按漫画分文件夹+annotations存JSON）
        self.train_images_dir = os.path.join(self.output_folder, 'train2017')
        self.val_images_dir = os.path.join(self.output_folder, 'val2017')
        self.test_images_dir = os.path.join(self.output_folder, 'test2017')
        self.annotations_dir = os.path.join(self.output_folder, 'annotations')  # 标注文件夹
        
        # 验证路径 + 创建输出目录
        self._validate_paths()
        self._create_output_dirs()
        
        # COCO类别映射
        self.category_id_map = {cat: i + 1 for i, cat in enumerate(self.extract_categories)}
        self.categories = [{"id": cat_id, "name": cat_name, "supercategory": "object"}
                          for cat_name, cat_id in self.category_id_map.items()]

    def _validate_paths(self):
        """验证原图像和标注路径存在"""
        for path in [self.annotations_folder, self.src_images_folder]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"原文件路径不存在: {path}")

    def _create_output_dirs(self):
        """创建最终输出目录结构（含漫画子文件夹的父目录+annotations）"""
        for dir_path in [self.train_images_dir, self.val_images_dir, self.test_images_dir, self.annotations_dir]:
            os.makedirs(dir_path, exist_ok=True)
        print(f"已创建输出目录：train2017、val2017、test2017、annotations")

    def get_available_books(self):
        """从标注文件夹获取可用书籍"""
        annotation_books = {f.replace('.xml', '') for f in os.listdir(self.annotations_folder) if f.endswith('.xml')}
        available_books = sorted(annotation_books)
        print(f"可处理书籍数量: {len(available_books)}")
        return available_books

    def split_books(self, books, ratios):
        """按比例划分书籍（支持空集）"""
        random.seed(42)
        random.shuffle(books)
        total = len(books)
        train_r, val_r, test_r = ratios
        total_r = sum(ratios)
        
        if total_r == 0:
            return {'train': [], 'val': [], 'test': []}
        
        train_cnt = int(total * train_r / total_r) if total_r != 0 else 0
        val_cnt = int(total * val_r / total_r) if total_r != 0 else 0
        test_cnt = total - train_cnt - val_cnt
        
        train_books = books[:train_cnt]
        val_books = books[train_cnt:train_cnt+val_cnt]
        test_books = books[train_cnt+val_cnt:]
        
        print(f"划分结果: 训练集{len(train_books)}本, 验证集{len(val_books)}本, 测试集{len(test_books)}本")
        return {'train': train_books, 'val': val_books, 'test': test_books}

    def parse_annotation_xml(self, book_name):
        """解析单本漫画的标注XML"""
        xml_path = os.path.join(self.annotations_folder, f"{book_name}.xml")
        if not os.path.exists(xml_path):
            print(f"警告: 标注文件不存在 {xml_path}")
            return {}
        
        tree = ET.parse(xml_path)
        root = tree.getroot()
        pages_data = {}
        
        for page in root.findall('.//page'):
            page_idx = int(page.get('index'))
            width = int(page.get('width', 1654))
            height = int(page.get('height', 1170))
            objects = []
            
            for cat in self.extract_categories:
                for obj in page.findall(f'.//{cat}'):
                    xmin = int(obj.get('xmin', 0))
                    ymin = int(obj.get('ymin', 0))
                    xmax = int(obj.get('xmax', width))
                    ymax = int(obj.get('ymax', height))
                    w = xmax - xmin
                    h = ymax - ymin
                    area = w * h
                    
                    if w > 0 and h > 0:
                        objects.append({
                            'id': obj.get('id'),
                            'category_id': self.category_id_map[cat],
                            'bbox': [xmin, ymin, w, h],
                            'area': area,
                            'iscrowd': 0,
                            'segmentation': []
                        })
            
            if objects:
                pages_data[page_idx] = {'width': width, 'height': height, 'objects': objects}
        return pages_data

    def _copy_image(self, src_img_path, dst_split_dir, book_name, page_idx):
        """
        复制图像到目标分割文件夹下的漫画子文件夹
        示例：train2017/漫画名/001.jpg
        """
        # 创建漫画子文件夹（如 train2017/OnePiece）
        book_dst_dir = os.path.join(dst_split_dir, book_name)
        os.makedirs(book_dst_dir, exist_ok=True)
        
        # 目标图像路径（保留原页码名）
        dst_img_path = os.path.join(book_dst_dir, f"{page_idx:03d}.jpg")
        
        # 仅当文件不存在时复制
        if not os.path.exists(dst_img_path):
            shutil.copy2(src_img_path, dst_img_path)
        
        # 返回相对路径（用于COCO的file_name字段）
        return os.path.join(book_name, f"{page_idx:03d}.jpg")

    def create_coco_file(self, books, split_name):
        """生成COCO标注（存到annotations文件夹）+ 按漫画分文件夹复制图像"""
        coco_data = {
            "images": [],
            "annotations": [],
            "categories": self.categories
        }
        img_id = 1
        ann_id = 1
        
        # 映射分割名称到图像文件夹
        split_to_img_dir = {
            'train': self.train_images_dir,
            'val': self.val_images_dir,
            'test': self.test_images_dir
        }
        dst_images_dir = split_to_img_dir[split_name]
        
        for book in tqdm(books, desc=f"处理{split_name}集（标注+按漫画分文件夹）"):
            pages_data = self.parse_annotation_xml(book)
            book_src_img_dir = os.path.join(self.src_images_folder, book)
            
            for page_idx, page_info in pages_data.items():
                src_img_path = os.path.join(book_src_img_dir, f"{page_idx:03d}.jpg")
                if not os.path.exists(src_img_path):
                    print(f"警告: 图像文件不存在 {src_img_path}，跳过")
                    continue
                
                # 复制图像到 [分割文件夹/漫画名/页码.jpg]，并获取相对路径
                relative_img_path = self._copy_image(src_img_path, dst_images_dir, book, page_idx)
                
                # 写入COCO图像信息（file_name为相对路径，如 OnePiece/001.jpg）
                coco_data["images"].append({
                    "id": img_id,
                    "file_name": relative_img_path,
                    "width": page_info['width'],
                    "height": page_info['height'],
                    "license": 0,
                    "date_captured": ""
                })
                
                # 写入标注信息
                for obj in page_info['objects']:
                    coco_data["annotations"].append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": obj['category_id'],
                        "bbox": obj['bbox'],
                        "area": obj['area'],
                        "iscrowd": obj['iscrowd'],
                        "segmentation": obj['segmentation']
                    })
                    ann_id += 1
                img_id += 1
        
        # 保存COCO标注到 annotations 文件夹
        filename_map = {
            'train': 'instances_train2017.json',
            'val': 'instances_val2017.json',
            'test': 'instances_test2017.json'
        }
        output_path = os.path.join(self.annotations_dir, filename_map[split_name])
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(coco_data, f, ensure_ascii=False, indent=2)
        print(f"已保存标注到 {output_path}（图像数：{len(coco_data['images'])}，标注数：{len(coco_data['annotations'])}）")

    def run(self, ratios, num_books=None):
        print("开始Manga109到COCO格式转换（按漫画分文件夹+标注放annotations）...")
        books = self.get_available_books()
        
        if num_books:
            books = books[:num_books]
            print(f"限制处理书籍数量: {num_books}")
        
        splits = self.split_books(books, ratios)
        
        # 生成标注+复制图像
        for split_name, split_books in splits.items():
            self.create_coco_file(split_books, split_name)
        
        print("\n预处理完成！最终输出结构：")
        print(f"- {self.output_folder}/train2017/[漫画名]/[页码].jpg （训练集图像）")
        print(f"- {self.output_folder}/val2017/[漫画名]/[页码].jpg （验证集图像）")
        print(f"- {self.output_folder}/test2017/[漫画名]/[页码].jpg （测试集图像）")
        print(f"- {self.output_folder}/annotations/instances_*.json （所有标注文件）")

def main():
    parser = argparse.ArgumentParser(description="Manga109转COCO格式（按漫画分文件夹+标注放annotations）")
    parser.add_argument("data_folder", help="数据集基础路径（兼容默认路径）")
    parser.add_argument("--output", "-o", help="输出文件夹（默认与data_folder相同）")
    parser.add_argument("--categories", "-c", nargs="+", default=["body", "text"], help="提取的类别（默认：body text）")
    parser.add_argument("--ratios", "-r", nargs=3, type=float, default=[0.8, 0.1, 0.1], help="train/val/test比例（支持0值）")
    parser.add_argument("--num_books", "-n", type=int, help="限制处理的书籍数量")
    parser.add_argument("--src_images", help="原图像文件夹路径（例如：/path/to/moved/images）")
    parser.add_argument("--src_annotations", help="原标注文件夹路径（例如：/path/to/moved/annotations）")
    
    args = parser.parse_args()
    
    try:
        converter = Manga109ToCOCO(
            data_folder=args.data_folder,
            output_folder=args.output,
            extract_categories=args.categories,
            src_images=args.src_images,
            src_annotations=args.src_annotations
        )
        converter.run(ratios=args.ratios, num_books=args.num_books)
    except Exception as e:
        print(f"错误：{e}")
        return 1
    return 0

if __name__ == "__main__":
    exit(main())