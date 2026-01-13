import json
import pandas as pd
 
# 读取日志文件并转换为DataFrame
with open("./AAA_output/log.txt", "r") as f:
    logs = [json.loads(line) for line in f.readlines()]
    
df = pd.DataFrame(logs)
df.to_csv("./AAA_output/log_to_csv.csv", index=False)