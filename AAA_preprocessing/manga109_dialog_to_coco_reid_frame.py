#!/usr/bin/env python3
import argparse
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from tqdm import tqdm

"""
Manga109 数据集预处理脚本（角色聚类 + 画格检测版）
修改内容：新增 frame (画格) 类别支持，ID=3
"""

class Manga109DialogToCOCO:
    def __init__(self, data_folder, dialog_folder, output_folder, ratios=[0.8, 0.1, 0.1]):
        self.data_folder = data_folder
        self.dialog_folder = dialog_folder
        self.output_folder = output_folder
        
        total_ratio = sum(ratios)
        if total_ratio == 0:
            raise ValueError("比例总和不能为0")
        self.ratios = [r / total_ratio for r in ratios]
        
        self.src_ann_dir = os.path.join(data_folder, 'annotations')
        self.src_img_dir = os.path.join(data_folder, 'images')
        
        # [修改点 1]：增加 frame 类别，ID 设为 3
        self.categories = [
            {"id": 1, "name": "body"}, 
            {"id": 2, "name": "text"},
            {"id": 3, "name": "frame"}
        ]
        
        self.active_splits = []
        if self.ratios[0] > 0: self.active_splits.append('train')
        if self.ratios[1] > 0: self.active_splits.append('val')
        if self.ratios[2] > 0: self.active_splits.append('test')

        self.datasets = {
            split: {'images': [], 'annotations': [], 'categories': self.categories, 'relations': []}
            for split in self.active_splits
        }
        
        self.img_id_counter = 1
        self.ann_id_counter = 1

    def process(self):
        # 注意：我们要以原始标注文件夹为准，因为坐标在那里
        books = [f.replace('.xml', '') for f in os.listdir(self.src_ann_dir) if f.endswith('.xml')]
        random.seed(42)
        random.shuffle(books)

        num_books = len(books)
        train_idx = int(num_books * self.ratios[0])
        val_idx = train_idx + int(num_books * self.ratios[1])
        
        book_splits = {}
        if 'train' in self.active_splits: book_splits['train'] = books[:train_idx]
        if 'val' in self.active_splits: book_splits['val'] = books[train_idx:val_idx]
        if 'test' in self.active_splits: book_splits['test'] = books[val_idx:]

        for split, split_books in book_splits.items():
            print(f"Processing split: {split}")
            for book in tqdm(split_books):
                # 1. 解析原始 XML (包含坐标和角色ID)
                orig_xml_path = os.path.join(self.src_ann_dir, f"{book}.xml")
                if not os.path.exists(orig_xml_path): continue
                tree_orig = ET.parse(orig_xml_path)
                root_orig = tree_orig.getroot()

                # 建立角色 ID 映射
                char_to_int_id = {}
                chars_node = root_orig.find('characters')
                if chars_node is not None:
                    for i, char in enumerate(chars_node.findall('character')):
                        char_to_int_id[char.get('id')] = i

                # 2. 解析 Dialog XML (仅用于建立关系)
                dialog_xml_path = os.path.join(self.dialog_folder, f"{book}.xml")
                rel_maps = {} # page_index -> {text_id -> speaker_id}
                if os.path.exists(dialog_xml_path):
                    tree_dialog = ET.parse(dialog_xml_path)
                    for d_page in tree_dialog.getroot().find('pages').findall('page'):
                        p_idx = d_page.get('index')
                        rel_maps[p_idx] = {rel.get('text_id'): rel.get('speaker_id') for rel in d_page.findall('speaker_to_text')}

                # 3. 遍历原始页面进行处理
                pages_node = root_orig.find('pages')
                for page in pages_node.findall('page'):
                    p_idx = page.get('index')
                    width = int(page.get('width'))
                    height = int(page.get('height'))
                    
                    img_filename = f"{int(p_idx):03d}.jpg"
                    relative_path = os.path.join(book, img_filename)
                    dest_img_dir = os.path.join(self.output_folder, f"{split}2017", book)
                    os.makedirs(dest_img_dir, exist_ok=True)
                    
                    src_img_path = os.path.join(self.src_img_dir, book, img_filename)
                    if os.path.exists(src_img_path):
                        shutil.copy(src_img_path, os.path.join(dest_img_dir, img_filename))
                    
                    self.datasets[split]['images'].append({
                        "id": self.img_id_counter, "file_name": relative_path, "width": width, "height": height
                    })

                    xml_to_int_id = {} # 存放当前页标注ID映射
                    
                    # 在原始 XML 中处理所有 body (坐标和 character 属性都在这里)
                    for body in page.findall('body'):
                        xml_id = body.get('id')
                        char_id_str = body.get('character')
                        
                        self.datasets[split]['annotations'].append({
                            "id": self.ann_id_counter,
                            "image_id": self.img_id_counter,
                            "category_id": 1,
                            "bbox": [int(body.get('xmin')), int(body.get('ymin')), 
                                     int(body.get('xmax')) - int(body.get('xmin')), 
                                     int(body.get('ymax')) - int(body.get('ymin'))],
                            "area": (int(body.get('xmax'))-int(body.get('xmin'))) * (int(body.get('ymax'))-int(body.get('ymin'))),
                            "iscrowd": 0,
                            "character_id": char_to_int_id.get(char_id_str, -1)
                        })
                        xml_to_int_id[xml_id] = self.ann_id_counter
                        self.ann_id_counter += 1

                    # 处理 Text 并在原始 XML 中读取坐标
                    page_texts = []
                    for text in page.findall('text'):
                        xml_id = text.get('id')
                        self.datasets[split]['annotations'].append({
                            "id": self.ann_id_counter,
                            "image_id": self.img_id_counter,
                            "category_id": 2,
                            "bbox": [int(text.get('xmin')), int(text.get('ymin')), 
                                     int(text.get('xmax')) - int(text.get('xmin')), 
                                     int(text.get('ymax')) - int(text.get('ymin'))],
                            "area": (int(text.get('xmax'))-int(text.get('xmin'))) * (int(text.get('ymax'))-int(text.get('ymin'))),
                            "iscrowd": 0,
                            "character_id": -1
                        })
                        page_texts.append((self.ann_id_counter, xml_id))
                        self.ann_id_counter += 1

                    # [修改点 2]：新增处理 Frame (画格)
                    for frame in page.findall('frame'):
                        # 简单的坐标提取逻辑，与 body/text 类似
                        xmin = int(frame.get('xmin'))
                        ymin = int(frame.get('ymin'))
                        xmax = int(frame.get('xmax'))
                        ymax = int(frame.get('ymax'))
                        w = xmax - xmin
                        h = ymax - ymin
                        
                        self.datasets[split]['annotations'].append({
                            "id": self.ann_id_counter,
                            "image_id": self.img_id_counter,
                            "category_id": 3, # 这里的 3 对应上面的 self.categories 中的 frame
                            "bbox": [xmin, ymin, w, h],
                            "area": w * h,
                            "iscrowd": 0,
                            "character_id": -1 # 画格没有角色 ID，统一设为 -1
                        })
                        self.ann_id_counter += 1

                    # 4. 建立关系 (结合 Dialog XML 的映射)
                    if p_idx in rel_maps:
                        for t_int, t_xml in page_texts:
                            s_xml = rel_maps[p_idx].get(t_xml)
                            if s_xml and s_xml in xml_to_int_id:
                                self.datasets[split]['relations'].append({
                                    "subject_id": t_int, "object_id": xml_to_int_id[s_xml], "category": "belongs_to"
                                })
                    
                    self.img_id_counter += 1

        # 保存结果
        ann_dir = os.path.join(self.output_folder, 'annotations')
        os.makedirs(ann_dir, exist_ok=True)
        for split in self.active_splits:
            with open(os.path.join(ann_dir, f"instances_{split}2017.json"), 'w') as f:
                json.dump(self.datasets[split], f)
            print(f"Generated instances_{split}2017.json with {len(self.datasets[split]['annotations'])} annotations.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="AAA_dataset/manga109/Manga109_released_2023_12_07")
    parser.add_argument("--dialog", default="AAA_dataset/manga109/Manga109Dialog")
    parser.add_argument("--output", default="AAA_dataset/manga109_coco_reid_enhanced_frame")
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    args = parser.parse_args()
    Manga109DialogToCOCO(args.data, args.dialog, args.output, args.ratios).process()