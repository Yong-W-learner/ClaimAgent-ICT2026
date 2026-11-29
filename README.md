# 智赔 ClaimAgent 核心微服务工程

第十一届华为ICT大赛（2026–2027）创新赛·赛题二（华为云 AgentArts）核心后端骨架，已按全员统一 JSON 契约完成模块化拆分，开箱即跑，可直接导出 `/openapi.json` 注册为 AgentArts 插件。

## 1. 目录结构与 3 人认领边界

- `app/schemas.py`：**全员锁死的统一接口契约**（不要随意破坏字段名）
- `app/services/evidence_service.py` & `app/routers/evidence.py`：**成员 B 认领**（把 `TODO(成员B)` 替换为真实 YOLOv8 / ExifTool / 跨案检索 / 图像鉴伪逻辑）
- `app/services/sigma_engine.py` & `app/services/pricing_and_qc.py` & `app/routers/decision.py`：**成员 C 认领**（SIGMA 推理引擎、确定性定损报价、反欺诈评分、确定性质控防幻觉已内置可运行 V1 版本）
- `data/auto_insurance_clauses.md`：**成员 A 直接上传**至华为云 AgentArts 原生知识库
- `data/parts_price_catalog.json` & `data/history_cases.json`：模拟价格工时库与历史案件底库
- `tests/test_end_to_end.py`：3 大核心场景（正常剐蹭 / 旧图跨案复用 / 缺件与质控防幻觉拦截）端到端测试

## 2. 本地一键运行

```bash
cd d:\HuaWei\ICT2026\claim_agent
pip install -r requirements.txt

# 1) 运行 3 大核心场景自检（无需启动服务器）
python -m tests.test_end_to_end

# 2) 启动 FastAPI 服务（自动生成 OpenAPI 3.0 文档）
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

启动后访问：
- Swagger 交互文档：`http://127.0.0.1:8000/docs`
- OpenAPI 3.0 JSON（直接导入华为云 AgentArts 插件）：`http://127.0.0.1:8000/openapi.json`

## 3. 接入华为云 AgentArts 步骤（成员 A）
1. 将本项目部署至华为云 ECS（开放 `8000` 端口或配置 Nginx HTTPS）。
2. 在 AgentArts 平台 → **插件/工具管理** → 选择 **OpenAPI 3.0 导入**，填入 `http://<ECS公网IP>:8000/openapi.json`（或上传导出的 JSON 文件）。
3. 将 `data/auto_insurance_clauses.md` 上传至 **AgentArts 原生知识库**，按二级标题分段并开启精排。
4. 在工作流中按以下顺序编排：
   - 收集材料 → 缺失则补件循环 → 并行调用 `E1/E2/E3/E5` 插件 + 多模态节点 `E4` → 调用 `/api/v1/decision/sigma` → 并行调用 `/api/v1/decision/quote` + 知识库条款检索 + `/api/v1/decision/fraud-score` → 调用 `/api/v1/decision/quality-check` → 按 `final_route` 条件分流输出。
