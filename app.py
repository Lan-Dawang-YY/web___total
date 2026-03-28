import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 设置页面配置
st.set_page_config(page_title="总人群创伤患者住院时长预测系统", layout="centered")

# 加载模型和特征列表
@st.cache_resource
def load_assets():
    model = joblib.load('lgbm_model.pkl')
    features = joblib.load('top_20_features.pkl')
    # 获取模型训练时的完整特征顺序
    full_features = model.feature_name_
    return model, features, full_features

model, features, full_features = load_assets()

# 界面标题
st.title("🏥 总人群创伤患者住院时长预测系统")
st.markdown("""
本系统基于LightGBM模型，通过输入的20个临床指标预测患者是否为长住院。
短住院:住院天数<14天
长住院:住院天数≥14天
""")

# 定义 20 个可见特征的详细描述、范围和默认值 (按用户指定顺序)
feature_info = {
    'ISS': {'label': 'ISS (损伤严重程度评分)', 'min': 1, 'max': 75, 'default': 20, 'help': '损伤严重程度评分'},
    'GCS': {'label': 'GCS (格拉斯哥昏迷评分)', 'min': 3, 'max': 15, 'default': 15, 'help': '格拉斯哥昏迷评分'},
    '年龄': {'label': '年龄', 'min': 0, 'max': 120, 'default': 49, 'help': '患者年龄'},
    '收缩压': {'label': '收缩压 (mmHg)', 'min': 30, 'max': 250, 'default': 134, 'help': '入院收缩压'},
    '脉搏': {'label': '脉搏 (次/分)', 'min': 30, 'max': 250, 'default': 89, 'help': '入院脉搏'},
    '四肢创伤': {'label': '四肢创伤 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 1, 'help': '是否有四肢损伤'},
    'BMI': {'label': 'BMI (体重指数)', 'min': 10.0, 'max': 60.0, 'default': 26.5, 'help': '体重指数'},
    '氧气补充': {'label': '氧气补充 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 0, 'help': '是否补充氧气'},
    '性别': {'label': '性别 (0:女, 1:男)', 'min': 0, 'max': 1, 'default': 1, 'help': '患者性别'},
    '创伤机制': {'label': '创伤机制 (1-6)', 'min': 1, 'max': 6, 'default': 4, 'help': '创伤发生机制'},
    '呼吸频率': {'label': '呼吸频率 (次/分)', 'min': 5, 'max': 80, 'default': 18, 'help': '入院呼吸频率'},
    '体温': {'label': '体温 (°C)', 'min': 20.0, 'max': 45.0, 'default': 36.6, 'help': '入院体温'},
    '胸部创伤': {'label': '胸部创伤 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 1, 'help': '是否有胸部损伤'},
    '医院床位': {'label': '医院床位 (1-4)', 'min': 1, 'max': 4, 'default': 2, 'help': '医院床位规模'},
    'EMS响应时间': {'label': 'EMS响应时间 (分)', 'min': 0, 'max': 1500, 'default': 11, 'help': '急救响应时间'},
    '医院级别': {'label': '医院级别 (1-3)', 'min': 1, 'max': 3, 'default': 1, 'help': '医院救治级别'},
    'EMS运转时间': {'label': 'EMS运转时间 (分)', 'min': 0, 'max': 1500, 'default': 46, 'help': '急救转运时间'},
    '合并症': {'label': '合并症 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 0, 'help': '是否有合并症'},
    '创伤类型': {'label': '创伤类型 (1-2)', 'min': 1, 'max': 2, 'default': 1, 'help': '创伤类型分类'},
    '体表创伤': {'label': '体表创伤 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 0, 'help': '是否有体表损伤'},
}

# 统一特征排序顺序
sorted_features = [
    'ISS', 'GCS', '年龄', '收缩压', '脉搏', '四肢创伤', 'BMI', '氧气补充', 
    '性别', '创伤机制', '呼吸频率', '体温', '胸部创伤', '医院床位', 
    'EMS响应时间', '医院级别', 'EMS运转时间', '合并症', '创伤类型', '体表创伤'
]

# 在主界面创建输入框
st.header("📋 请填写患者临床指标")
cols = st.columns(2)
input_data = {}

for i, feat in enumerate(sorted_features):
    info = feature_info[feat]
    with cols[i % 2]:
        if isinstance(info['default'], int):
            val = st.number_input(info['label'], min_value=int(info['min']), max_value=int(info['max']), value=int(info['default']), help=info['help'], key=feat)
        else:
            val = st.number_input(info['label'], min_value=float(info['min']), max_value=float(info['max']), value=float(info['default']), format="%.1f", help=info['help'], key=feat)
        input_data[feat] = val

# 居中显示预测按钮
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🚀 开始预测", use_container_width=True, type="primary"):
    # 针对总人群模型的特征映射 (将 UI 名称映射回模型训练时的名称)
    mapping = {
        'EMS运转时间': 'EMS转运时间',
    }
    
    # 构建最终传给模型的字典
    model_input = {}
    for k, v in input_data.items():
        model_input[mapping.get(k, k)] = v
        
    # 按照模型训练时的原始顺序构建 DataFrame
    input_df = pd.DataFrame([model_input])[full_features]
    
    # 获取概率和分类
    prob = model.predict_proba(input_df)[0][1]
    prediction = "长住院 (Long Stay)" if prob >= 0.5 else "短住院 (Short Stay)"
    
    # 显示结果
    st.divider()
    st.subheader("预测结果")
    
    if prob >= 0.5:
        st.error(f"该患者预测结果为: **{prediction}**")
    else:
        st.success(f"该患者预测结果为: **{prediction}**")
        
    st.write(f"长住院的预测概率为: **{prob:.2%}**")
    st.progress(float(prob))

st.divider()
st.info("注：本系统仅供学术研究参考，不作为临床诊断的唯一依据。")
