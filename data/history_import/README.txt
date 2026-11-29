历史图片批量入库

1. 把用于历史库的原始图片复制到这个文件夹，或者在清单里填写图片的绝对路径。
2. 用 Excel 或文本编辑器打开 manifest.csv。保留第一行表头，每张图片填一行。
3. 字段说明：
   image_id：每张图片的唯一编号，例如 HIST-IMG-001，不能重复。
   case_id：图片对应的历史案件编号。同一案件的多张图片填写相同编号。
   accident_date：该案件的事故发生日期，格式 YYYY-MM-DD，不是自动读取的拍摄日期。
   image_path：图片路径，相对路径以 manifest.csv 所在文件夹为起点，例如 photo01.jpg。
   incident_id：同一次事故涉及多个关联案件时使用；不知道就留空。
   plate_number：已经核实的车牌；不知道就留空。不要根据照片猜填。
4. 在项目根目录运行：
   .\.venv\Scripts\python.exe -X utf8 -m app.history_cli import --manifest data/history_import/manifest.csv --check
5. 清单检查通过后，删除命令最后的 --check 再运行一次，完成持久化入库。
6. 查看入库结果：
   .\.venv\Scripts\python.exe -X utf8 -m app.history_cli list

空白示例行（仅说明格式，不代表真实资料）：
HIST-IMG-001,实际案件编号,实际事故日期,photo01.jpg,,

CSV 保存为 UTF-8 编码。路径中有逗号时，用英文双引号包住该字段。
没有真实历史案件时可自行准备模拟事故材料，但应明确标记为演示资料。
本目录空模板不会自动导入任何照片；批量导入不覆盖旧编号，失败时整批回滚。
