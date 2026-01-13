#!/usr/bin/env python3
import argparse
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from tqdm import tqdm

class Manga109DialogToCOCO:
    def __init__(self, data_folder, dialog_folder, output_folder, ratios=[0.8, 0.1, 0.1]):
        self.data_folder = data_folder
        self.dialog_folder = dialog_folder
        self.output_folder = output_folder
        
        # 验证比例合法性
        total_ratio = sum(ratios)
        if total_ratio == 0:
            raise ValueError("比例总和不能为0")
        self.ratios = [r / total_ratio for r in ratios] # 归一化处理
        
        self.src_ann_dir = os.path.join(data_folder, 'annotations')
        self.src_img_dir = os.path.join(data_folder, 'images')
        
        self.categories = [
            {"id": 1, "name": "body"},
            {"id": 2, "name": "text"}
        ]
        
        # 只有比例大于0的集合才会初始化
        self.active_splits = []
        if self.ratios[0] > 0: self.active_splits.append('train')
        if self.ratios[1] > 0: self.active_splits.append('val')
        if self.ratios[2] > 0: self.active_splits.append('test')

        self.datasets = {
            split: {'images': [], 'annotations': [], 'relations': [], 'categories': self.categories}
            for split in self.active_splits
        }
        
        self.ann_id_counter = 1
        self.img_id_counter = 1

    def parse_dialog_xml(self, xml_path):
        """解析对话关联XML，建立 text_id -> speaker_id (body id) 的映射"""
        rel_map = {}
        if not os.path.exists(xml_path):
            return rel_map
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for rel in root.findall('.//speaker_to_text'):
            t_id = rel.get('text_id')
            s_id = rel.get('speaker_id')
            if t_id and s_id:
                rel_map[t_id] = s_id
        return rel_map

    def process(self):
        books = sorted([d for d in os.listdir(self.src_ann_dir) if d.endswith('.xml')])
        random.seed(42) # 固定随机种子以便复现
        random.shuffle(books)
        
        # 计算书籍划分的断点
        num_books = len(books)
        tr_end = int(num_books * self.ratios[0])
        vl_end = tr_end + int(num_books * self.ratios[1])
        
        split_map = {
            'train': books[:tr_end],
            'val': books[tr_end:vl_end],
            'test': books[vl_end:]
        }

        for split in self.active_splits:
            split_books = split_map[split]
            if not split_books:
                print(f"Skipping {split} split as it has 0 books.")
                continue

            print(f"Processing {split} split ({len(split_books)} books)...")
            split_img_dir = os.path.join(self.output_folder, f"{split}2017")
            
            for book_xml in tqdm(split_books):
                book_name = book_xml.replace('.xml', '')
                rel_map = self.parse_dialog_xml(os.path.join(self.dialog_folder, book_xml))
                
                tree = ET.parse(os.path.join(self.src_ann_dir, book_xml))
                for page in tree.getroot().findall('.//page'):
                    page_idx = page.get('index')
                    image_path_relative = f"{book_name}/{page_idx.zfill(3)}.jpg"
                    src_img = os.path.join(self.src_img_dir, image_path_relative)
                    
                    if not os.path.exists(src_img): continue
                    
                    # 复制图片
                    dst_img = os.path.join(split_img_dir, image_path_relative)
                    os.makedirs(os.path.dirname(dst_img), exist_ok=True)
                    shutil.copy(src_img, dst_img)
                    
                    img_id = self.img_id_counter
                    self.datasets[split]['images'].append({
                        "id": img_id, "file_name": image_path_relative,
                        "width": int(page.get('width')), "height": int(page.get('height'))
                    })
                    self.img_id_counter += 1

                    xml_to_int_id = {}
                    page_texts = []

                    # 处理 Body
                    for body in page.findall('body'):
                        x, y, w, h = int(body.get('xmin')), int(body.get('ymin')), \
                                     int(body.get('xmax'))-int(body.get('xmin')), int(body.get('ymax'))-int(body.get('ymin'))
                        xml_id = body.get('id')
                        self.datasets[split]['annotations'].append({
                            "id": self.ann_id_counter, "image_id": img_id, "category_id": 1,
                            "bbox": [x, y, w, h], "area": w*h, "iscrowd": 0, "xml_id": xml_id
                        })
                        xml_to_int_id[xml_id] = self.ann_id_counter
                        self.ann_id_counter += 1

                    # 处理 Text
                    for text in page.findall('text'):
                        x, y, w, h = int(text.get('xmin')), int(text.get('ymin')), \
                                     int(text.get('xmax'))-int(text.get('xmin')), int(text.get('ymax'))-int(text.get('ymin'))
                        xml_id = text.get('id')
                        self.datasets[split]['annotations'].append({
                            "id": self.ann_id_counter, "image_id": img_id, "category_id": 2,
                            "bbox": [x, y, w, h], "area": w*h, "iscrowd": 0, "xml_id": xml_id
                        })
                        xml_to_int_id[xml_id] = self.ann_id_counter
                        page_texts.append((self.ann_id_counter, xml_id))
                        self.ann_id_counter += 1

                    # 建立配对关系
                    for t_int, t_xml in page_texts:
                        s_xml = rel_map.get(t_xml)
                        if s_xml and s_xml in xml_to_int_id:
                            self.datasets[split]['relations'].append({
                                "subject_id": t_int, "object_id": xml_to_int_id[s_xml], "category": "belongs_to"
                            })

        # 保存结果
        ann_dir = os.path.join(self.output_folder, 'annotations')
        os.makedirs(ann_dir, exist_ok=True)
        for split in self.active_splits:
            with open(os.path.join(ann_dir, f"instances_{split}2017.json"), 'w') as f:
                json.dump(self.datasets[split], f)
            print(f"Generated instances_{split}2017.json with {len(self.datasets[split]['relations'])} relations.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="AAA_dataset/manga109/Manga109_released_2023_12_07")
    parser.add_argument("--dialog", default="AAA_dataset/manga109/Manga109Dialog")
    parser.add_argument("--output", default="AAA_dataset/manga109_coco_enhanced")
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1], help="train val test 比例")
    args = parser.parse_args()

    converter = Manga109DialogToCOCO(args.data, args.dialog, args.output, args.ratios)
    converter.process()