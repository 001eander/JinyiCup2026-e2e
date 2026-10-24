# 多文件提交包清单

平台提交从 AIStudio 文件树手勾文件。每次必须展开并全选以下包内文件，不能只勾根目录四项，也不能漏掉 `jinyicup/` 包。当前固定清单共 16 个文件：

## `jinyicup/` 包

- `jinyicup/__init__.py`
- `jinyicup/config.py`
- `jinyicup/datasources.py`
- `jinyicup/bars.py`
- `jinyicup/features.py`
- `jinyicup/targets.py`
- `jinyicup/models.py`
- `jinyicup/checkpoint.py`
- `jinyicup/metrics.py`
- `jinyicup/training.py`
- `jinyicup/inference.py`
- `jinyicup/api.py`

## 根目录

- `submission_main.py`
- `e2e_predict.ipynb`
- `transformer_model.json`
- `config.json`

`transformer_model.json` 是被 `.gitignore` 排除的 checkpoint；`config.json` 是默认提交配置，不要用 `configs/experiments/` 下的实验配置替代。checkpoint 与 config 必须一致。

提交前在干净工作区、仅保留上述提交文件的目录中执行 clean import，确认包相对导入和根入口都能独立加载：

```bash
python -c "import jinyicup.api; import submission_main"
```

随后在平台文件树逐项全选 16 个文件并核对数量，再提交。评分入口仍是 `main(datasources, start_date, end_date)`；平台加载 checkpoint 后只推理、不重训。提交后的 submission id、commit 与公榜结果登记到 [`docs/submissions.md`](submissions.md)。
