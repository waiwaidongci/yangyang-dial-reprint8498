# 钟表字盘返印编码册

小型传统机器学习后端。分组折外平滑目标编码、未知类别回退。提供台账校验与导入、参数校验与同步计算、结果复核和 CSV 导出。完整业务口径见 [BUSINESS.md](BUSINESS.md)。

## 本地运行

```sh
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19340/api/health
curl -fsS http://127.0.0.1:19340/api/spec
```

API 默认监听 `127.0.0.1:19340`。接口文档在 `/api/docs`，机器可读规范在 `/api/openapi.json`。数据保存在 SQLite 具名卷中，`docker compose down` 后仍可使用。服务首次启动会装载模拟业务数据。

| 本地演示账号 | 口令 | 权限 |
|---|---|---|
| `analyst@demo.local` | `Demo-2611!` | 导入数据、运行计算、核对结果 |
| `admin@demo.local` | `Demo-2611!` | 分析员权限及结果复核 |
| `viewer@demo.local` | `Demo-2611!` | 查阅来源、已批准的结果并导出 CSV |

## API 工作流

1. `POST /api/auth/login` 接收带 `email`、`password` 的 JSON。后续业务请求通过 `Authorization: Bearer <access_token>` 鉴权。
2. `GET /api/spec` 查看 CSV 列、参数和结果口径。`GET /api/datasets` 查找演示台账，或用 `POST /api/datasets` 提交带 `name`、`csv` 的 JSON。
3. `POST /api/runs` 提交 `dataset_id`、`label` 和可选的 `settings`。响应包含运行 ID 及最终状态。`GET /api/runs/{id}` 返回业务指标、表格或失败原因。
4. 负责人调用 `POST /api/runs/{id}/review`，提交 `decision`（`approved` 或 `rejected`）和 `note`。批准后可通过 `GET /api/runs/{id}/export/{table_key}` 下载业务表。表名和字段从运行结果取得。

## 平滑换档盲评

换档先按历史折外印版 Brier 挑备选档（同分取小档），再用一组未揭盲的盲评批逐批比较两档误差。盲评批不进拟合，揭盲前接口不返回标签或误差，算齐后才出结果。

1. `POST /api/tiers/preview` 传 `dataset_id` 与可选 `candidates`，只按历史折外印版 Brier 排备选档，不创建申请。
2. `POST /api/tiers/applications` 传 `label`、`dataset_id`、可选 `candidates` 与整组 `batches`（每个含 `batch_id` 与 `pieces`）。重叠批号只放一份整组开评，重传仍认原申请。
3. `POST /api/tiers/applications/{id}/batches/{batch_id}/unveil` 由负责人逐批提交 `labels`（记录号到 0/1）。全部揭盲后自动算齐并出结论；每批都不变差且至少一批变好才换档，现用档已被换走则只留档。
4. `POST /api/tiers/applications/{id}/withdraw` 在未揭盲时可撤回；`GET /api/tiers/applications/{id}/export/{key}` 在算齐后导出 `tier_batch_comparison`、`tier_candidates`。`GET /api/tiers/state` 查当前现用档。

## 代码与配置

- `backend/src/domain` 实现数据规范、模拟样本和业务算法。
- `backend/src/services` 与 `backend/src/models` 实现台账、计算、用户权限和复核记录。
- `backend/src/routes`、`schemas` 和 `controllers` 提供 FastAPI 接口与输入输出约束。
- `backend/migrations` 和 `backend/scripts` 提供 SQLite 初始化和可重复执行的演示数据装载。

可在 `.env` 中配置 `BACKEND_PORT`、`SEED_DEMO` 和 `JWT_SECRET`。演示账号、默认签名密钥及模拟台账用于本地验证。启用演示数据也可执行 `docker compose exec -T backend python -m scripts.seed_demo`。
