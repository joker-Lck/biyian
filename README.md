# 笔鉴 · 笔迹比对智能分析助手（v2.0）

面向调解、诉讼准备的**笔迹比对辅助筛查工具**：上传检材与样本，系统做全量交叉量化比对，并由视觉模型逐条解释符合点与差异点，生成对齐 GB/T 37239—2018 与 SF/T 0138—2023 体例的分析报告；另含电子签名（PDF 签名 + RFC 3161 时间戳 + CMS 验签）检验页。

> 定位：鉴定前的辅助筛查与特征整理，**不构成司法鉴定意见**，不评价证据证明力。

---

## 一、环境要求

- Python 3.10+（推荐 3.12 / 3.14）
- 依赖：`opencv-python-headless`、`numpy`、`Pillow`、`python-docx`、`pypdf`
- 前端已构建在 `frontend/dist`，运行时无需 Node.js

## 二、安装

```bash
cd 笔鉴-笔迹比对智能分析助手-v2.0
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 三、配置视觉模型（可选）

```bash
cp .env.example .env
# 编辑 .env：LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
```

- **不填 `.env`**：自动进入离线 mock 模式，流程可跑，但文字分析为固定演示文本；
- **填写后**：进入视觉模型模式，图片会以 base64 发送到所配置的端点。

> 隐私提示：视觉模型模式下，检材/样本图片会发送到 `LLM_BASE_URL` 指向的服务；请使用本地模型或已签署数据处理协议的合规端点。离线 mock 模式不发起外部请求。

## 四、启动

```bash
python -m app.server --port 8010
```

浏览器打开 `http://127.0.0.1:8010`。

- macOS：`./启动笔鉴-mac.command [端口]`（默认 8011）
- Windows：双击 `启动笔鉴演示.bat`
- 命令行比对：

```bash
python -m app.cli compare -q demo/samples/writer_a-检材.png \
  -s demo/samples/writer_a-样本1.png demo/samples/writer_b-样本1.png \
  --llm mock -o 报告.md --docx 报告.docx
```

- 命令行电子签名检验：

```bash
python -m app.tsa demo/真实签名-B-B.pdf
python -m app.tsa demo/真实签名-篡改.pdf
```

## 五、目录说明

```
app/            后端（比对、评级、报告、归档、TSA、验签）
frontend/       Vue 3 源码 + 已构建 dist（运行时由后端托管）
demo/           演示样例：手写样例图、真实签名 PDF、篡改样例、样例报告
docs/           功能说明、技术文档、评级依据说明、非正常笔迹分类、演示脚本
tools/          测试脚本、样例生成、签名 PDF 生成、历史数据修复
标准文本/        GB/T 37239—2018、SF/T 0138—2023 文本（仅供对照）
data/           首次运行自动创建：biyian.db、tsa_history.db
archive/        旧文件式归档（可选）
```

## 六、功能概览

- **手写笔迹比对**：检材 1–5 张 × 样本 1–500 张；五项特征加权打分；Top-5 视觉模型深析；评级（基本符合 / 稍有差异 / 差异显著 / 差异明显）；评级依据（分项权重、饱和标记、噪声底）；九章报告与 Word 导出。
- **拍摄件矫正**：手机/相机拍摄的手写件自动矫正——去阴影与光照拉平（Doc-Image-Tool 算法，MIT）、纸边透视矫正（拍歪）、弯曲页去弯曲（page-dewarp，MIT，可选安装）；镜头径向畸变需相机标定，不在范围。
- **预筛剔除**：明显草书、明显复印件/打印件、书写状态不相当的样本不参与评级，但原图与理由保留在复审包 `04-AI已筛除样本（附理由）/`。
- **人工复审**：按档位分类打包，线下归类、网页回填；可勾选「建议纳入比对」推翻筛除并局部重算。
- **电子签名**：RFC 3161 令牌解析、PAdES 分级（B-B / B-T / B-LT / B-LTA）、CMS 签名值验签（RSA PKCS#1 v1.5），篡改可检出。

## 七、测试

```bash
python tools/test_bands.py
python tools/test_legibility.py
python tools/test_prescreen.py
python tools/test_reinclude.py
python tools/test_review_excluded.py
python tools/test_pdfsig.py        # 需本机 openssl
```

## 八、数据与隐私

- 分析记录、原图、复审记录保存在本机 `data/biyian.db`；
- 复审包 zip 含检材/样本原图，下载后请妥善保管；
- 归档未加密、服务无鉴权，默认仅绑定 `127.0.0.1`，请勿暴露到公网；
- 演示/分享前请自行遮盖姓名、证件号、金额等个人信息。

## 九、已知局限

- 评级阈值 65 / 55 / 35 **未经标注集校准**；Hu 矩与投影分项存在饱和；打分对检材/样本指定方向不完全对称；
- 1–2 份样本也会评级，但类内变异未知、置信度为低；
- 视觉模型存在幻觉与锚定效应，重要结论须人工回看原图；
- 电子签名仅支持 RSA 验签，不校验证书链与吊销状态；
- 详见 `docs/详细技术文档.md` 第六章与 `docs/评级依据与门控说明.md`。

## 十、版本

v2.0（2026-11-24）：评级口径改为 65/55/35 与档位多数聚合；新增预筛剔除与人工推翻重算；电子签名改为 ETSI PAdES 分级并增加 CMS 验签。
