# 跨案图片检索使用说明

## 已实现的链路
历史图片入库 → 保存原图、案件信息、SHA-256、64位pHash、1280维视觉向量 → 新图片检索 → 返回重复/相似候选 → 案件关系区分。

向量使用 MobileNetV2 全局池化特征，CPU 本地推理。模型来源和校验值见 models/README.md。这是一版可运行的视觉相似检索基线，不等同于车险专用检索精度。

## 启动
在项目根目录执行：
```powershell
.\.venv\Scripts\python.exe -X utf8 -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.setup_retrieval
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
已运行的旧服务须先 Ctrl+C，再启动；无需重复安装已存在的模型。

## 无污染演示
在项目根目录运行：
```powershell
.\.venv\Scripts\python.exe -X utf8 -m app.history_cli demo --image tests/test1.jpg
```
会输出原图、压缩缩放图、本案重复三项结果。使用独立临时库，退出即删除，不写入正式历史库。

## 直接用现有照片验证
第一次将测试照片作为演示历史材料入库。日期和案件编号仅为演示信息，不代表真实保险记录：
```powershell
.\.venv\Scripts\python.exe -X utf8 -m app.history_cli add --image tests/test1.jpg --image-id DEMO-PHOTO-001 --case-id DEMO-OLD-001 --date 2024-08-07
.\.venv\Scripts\python.exe -X utf8 -m app.history_cli search --image tests/test1.jpg --case-id DEMO-NEW-001
```
第二条应命中 cross_case_exact。再用 --case-id DEMO-OLD-001 检索，应返回 same_case_duplicate，风险方向 neutral。
同一 image-id 只允许入库一次，重复会报错；再次测试直接运行 search。
检索支持 png/jpg 等 Pillow 能解码的常用格式。查询本身不会把新图写入历史库。

## AgentArts HTTP 接口
### 历史入库 POST /api/v1/evidence/history-image
必填 image_id、case_id、accident_date（YYYY-MM-DD）、image_base64；可选 incident_id、plate_number。
返回图片指纹、模型版本和向量维度。原图与索引同存SQLite，避免图片路径迁移失效。不要向未授权用户开放历史入库权限。

### 检索 POST /api/v1/evidence/cross-case
沿用原接口，必填 claim_id、image_base64；可选：
- photo_id：当前照片编号。
- incident_id：同一事故的关联编号，供关联案件去风险化。
- plate_number：已核实的车牌字段；仅与历史字段对照，不做OCR。
- retrieval_top_k：1～50，默认5。
- phash_threshold：默认6，64位感知哈希距离阈值。
- vector_threshold：默认0.85，余弦相似度阈值。

返回仍是 EvidenceNode。details.matches 包含图片/案件编号、历史事故日期、指纹距离、向量相似度、命中方式和待核实说明；details.model_version 记录特征算法与权重哈希。

## 如何解读结果
- cross_case_exact：不同案件中发现完全一致的文件，提示核实是否为关联材料，非直接欺诈定论。
- cross_case_near_duplicate：指纹接近，提示核对车牌、损伤、背景细节。本版不自动完成局部图像验证。
- visual_candidate：只有视觉相似，返回中性候选，不能据此认定同图。
- same_case_duplicate：本案重复材料，返回中性。
- related_incident：调用方提供相同 incident_id，返回中性，关联编号须来自可信业务信息。
- 未命中：只代表当前图库和阈值下未召回；risk_direction 为 neutral。
- 图库为空、模型缺失、索引版本不一致：明确返回无法核验或工具错误，不假装检索通过。

本版不会自动确认车牌、旧伤、事故真实性；历史 accident_date 也不是照片拍摄时间，不能直接写成 SIGMA capture_date 断言。保留候选依据，供后续多模态复核和SIGMA使用。

## 云端迁移
- CLAIM_IMAGE_DB：SQLite文件绝对路径；须放持久化数据卷。默认 data/image_index.sqlite3。
- CLAIM_IMAGE_MODEL：模型绝对路径。默认 models/mobilenetv2-12.onnx。
- 数据库内保存原图，迁移时完整复制SQLite即可；停止写入后备份，或使用SQLite备份接口。
- 本版扫描内存中的向量做余弦检索，适合小型演示图库。扩大后可换向量数据库，HTTP请求结构保持一致。
- 模型改变时，须用原始图片重新生成全部索引，不能混用不同版本向量。
- 正式上云前由网关配置认证、HTTPS和请求体大小限制。示例服务地址127.0.0.1仅供本地使用。
- mock_scenario 仅为现有测试保留；真实调用不要传此字段，生产入口应禁用模拟模式。

## 验证与清理
运行 python -m pytest -q。跨案测试会用真实模型和自动清理的临时库，HTTP回归启动独立端口，不使用正在运行的用户服务，不污染正式图库。
默认空库需要用户自行入库，测试不会把用户照片自动标记成历史案件。
运行时数据库、模型、源代码及回归测试是正式资产；下载中间文件与测试临时库会清理。

## CSV 批量入库
模板：data/history_import/manifest.csv。图片可以放同目录，image_path 填文件名；绝对路径也支持。字段解释见同目录 README.txt。
先填写真实案件编号、事故日期和图片路径；无资料时保持空模板，不会自动把测试照片加入正式库。
在项目根目录执行：
```powershell
.\.venv\Scripts\python.exe -X utf8 -m app.history_cli import --manifest data/history_import/manifest.csv --check
.\.venv\Scripts\python.exe -X utf8 -m app.history_cli import --manifest data/history_import/manifest.csv
.\.venv\Scripts\python.exe -X utf8 -m app.history_cli list
```
--check 验证清单、图片可读性、日期和编号，不进行模型推理或入库。空清单会明确提示填写资料。
相对图片路径以 CSV 所在目录为基准，CSV 保存为 UTF-8（支持 BOM）。
正式导入按事务整批提交；若第二张图片失败，第一张也会回滚。已有编号不会覆盖，需要先核对清单。
list 显示图片数、案件数和记录摘要，可在重启服务后再次运行验证持久化。
导入时应暂停对清单和原图的编辑。CLI 是本地管理员工具，不将本地路径接收能力开放到HTTP接口。
