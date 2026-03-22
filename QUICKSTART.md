# QUICKSTART

## 1. 安装

```bash
pip install -r requirements.txt
```

## 2. 生成模拟数据并跑单例

```bash
python main.py --mode single --patients 12
```

## 3. 批量运行

```bash
python main.py --mode batch --patients 24
```

## 4. 模型评估

```bash
python main.py --mode evaluate --patients 30
```

## 5. 单独导出模拟数据

```bash
python main.py --mode export-data --patients 180
```

导出目录：`data/simulated/`

## 6. 演示脚本

```bash
python examples/demo.py
```

## 7. 当前版本特点

- CPU 可运行
- 默认不依赖闭源 API
- 保留 CoT / RAG / prediction 架构
- 用临床表型代替 WSI
- 用慢性病功能基因集代替肿瘤功能基因集
