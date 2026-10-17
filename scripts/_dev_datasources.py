"""本地开发用的数据源映射 (只在仓库里的脚本使用, 不随提交上传)。

提交环境由平台通过 main(datasources, ...) 注入验证集表名, 代码不会读这里的名字。
"""

DEV_DATASOURCES = {
    "bar30m": "cpt_jyc_2026_stock_bar30m",
    "bar1m": "cpt_jyc_2026_stock_bar1m",
    "instruments": "cpt_jyc_2026_instruments",
    "vwap": "cpt_jyc_2026_vwap",
}
