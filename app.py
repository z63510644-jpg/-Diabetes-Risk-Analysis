from __future__ import annotations
import streamlit as st
from ml_model import DATA_PATH, FEATURES, FEATURE_LABELS, predict_probability, recommendations, risk_band, train_and_evaluate

st.set_page_config(page_title="Diabetes Risk Analysis", page_icon="✦", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Cairo:wght@400;500;600;700;800&display=swap');
.stApp{background:#F7F3EA;color:#1D2D28}.block-container{max-width:1120px;padding-top:1.5rem;padding-bottom:3rem}
h1,h2,h3,p,div,span,label{font-family:'DM Sans','Cairo',sans-serif}
.hero{background:#254C42;color:#F7F3EA;padding:2rem 2.2rem;border-radius:24px;margin:1rem 0 1.3rem}
.hero h1{color:#F7F3EA;font-size:2.15rem;margin:.3rem 0;letter-spacing:-.04em}.hero p{color:#D7E3DC;margin:0}
.eyebrow{color:#E4A18C;font-weight:700;font-size:.75rem;letter-spacing:.14em;text-transform:uppercase}
.risk{background:#FFFCF6;border:1px solid #E7E0D3;border-radius:22px;padding:1.5rem}
.risk-number{font-size:3.6rem;font-weight:800;line-height:1.1;letter-spacing:-.06em}
div.stButton>button,div.stFormSubmitButton>button{border-radius:13px;min-height:2.8rem;font-weight:700;transition:all .16s ease}
div.stButton>button:hover,div.stFormSubmitButton>button:hover{transform:translateY(-1px)}
div[data-testid="stMetric"]{background:#FFFCF6;border:1px solid #E7E0D3;padding:1rem;border-radius:16px}
[data-testid="stForm"]{border:1px solid #E7E0D3;background:#FFFCF6;padding:1.2rem;border-radius:20px}
</style>
""", unsafe_allow_html=True)

T = {
"en":{
"eyebrow":"EDUCATIONAL HEALTH SCREENING","title":"Diabetes Risk Analysis","subtitle":"A machine-learning demonstration that turns health indicators into an understandable estimate.",
"input":"Health information","results":"Your results","intro":"Enter the available measurements. The model uses the same eight features used during training.",
"age":"Age (years)","preg":"Number of pregnancies","glucose":"2-hour glucose (mg/dL)","bp":"Diastolic blood pressure (mmHg)","skin":"Triceps skinfold (mm)","insulin":"2-hour serum insulin (µU/mL)","bmi":"BMI (kg/m²)","pedigree":"Family-history indicator score","pedigree_help":"A dataset-specific score derived from family-history information; it is not a simple Yes/No answer.",
"unknown":"Measurement unavailable","demo":"Example profile","manual":"Manual entry","low_demo":"Low illustrative example","mid_demo":"Moderate illustrative example","high_demo":"High illustrative example",
"analyze":"Analyze my information","back":"Edit information","estimated":"Model-estimated probability","low":"Low indicator","moderate":"Moderate indicator","high":"High indicator",
"low_sentence":"The model found a lower likelihood of a positive diabetes label in its training dataset.","moderate_sentence":"The model found an intermediate likelihood. Reviewing the result with a healthcare professional may be helpful.","high_sentence":"The model found a higher likelihood. Arrange a medical review and appropriate confirmatory testing.",
"advice":"Recommendations","model":"Model details","selected":"Selected model","metrics":"Held-out test metrics","accuracy":"Accuracy","precision":"Precision","recall":"Recall","f1":"F1 score","auc":"ROC-AUC",
"disclaimer":"Important limitation","disclaimer_text":"This is an educational model, not a medical device or diagnosis. Its 768 training records are from women aged 21+ of Pima heritage. The percentage is calibrated to this limited dataset and is not a validated personal or future-onset probability for other populations. Confirm health concerns with a qualified healthcare professional. Low / Moderate / High bands are display-only cutoffs, not clinical thresholds.",
"data_note":"The source dataset records 2-hour glucose tolerance measurements, not fasting glucose. Zero values for glucose, blood pressure, skinfold, insulin, and BMI are treated as missing and imputed during training.",
"footer":"No entered health information is saved to a database by this app.","error":"The model could not be loaded. Check that data/diabetes.csv is included and dependencies are installed.","unknown_help":"Leave this measurement unavailable; the model will impute a training-set median.","inputs":"Inputs used for this estimate","not_available":"Not available"
},
"ar":{
"eyebrow":"أداة تعليمية للتوعية الصحية","title":"تحليل مخاطر السكري","subtitle":"نموذج تعليمي للتعلم الآلي يحوّل المؤشرات الصحية إلى تقدير مفهوم.",
"input":"البيانات الصحية","results":"نتيجتك","intro":"أدخل القياسات المتاحة. يستخدم النموذج الخصائص الثمانية نفسها التي دُرّب عليها.",
"age":"العمر (بالسنوات)","preg":"عدد مرات الحمل","glucose":"جلوكوز بعد ساعتين (mg/dL)","bp":"ضغط الدم الانبساطي (mmHg)","skin":"سُمك ثنية الجلد بالعضد (mm)","insulin":"الإنسولين بعد ساعتين (µU/mL)","bmi":"مؤشر كتلة الجسم (kg/m²)","pedigree":"مؤشر التاريخ العائلي","pedigree_help":"قيمة رقمية مرتبطة بالتاريخ العائلي في مجموعة البيانات، وليست إجابة نعم أو لا.",
"unknown":"القياس غير متوفر","demo":"بيانات تجريبية","manual":"إدخال يدوي","low_demo":"مثال توضيحي منخفض","mid_demo":"مثال توضيحي متوسط","high_demo":"مثال توضيحي مرتفع",
"analyze":"حلّل البيانات","back":"تعديل البيانات","estimated":"الاحتمالية المقدّرة بواسطة النموذج","low":"مؤشر منخفض","moderate":"مؤشر متوسط","high":"مؤشر مرتفع",
"low_sentence":"وجد النموذج احتمالية أقل لظهور نتيجة إيجابية للسكري ضمن بيانات التدريب.","moderate_sentence":"وجد النموذج احتمالية متوسطة. قد تكون مراجعة النتيجة مع مختص صحي مفيدة.","high_sentence":"وجد النموذج احتمالية أعلى. يُنصح بمراجعة مختص صحي ومناقشة الفحوصات التأكيدية المناسبة.",
"advice":"نصائح وتوصيات","model":"تفاصيل النموذج","selected":"النموذج المختار","metrics":"مقاييس الاختبار المنفصل","accuracy":"الدقة","precision":"الإحكام","recall":"الاستدعاء","f1":"درجة F1","auc":"المساحة تحت منحنى ROC",
"disclaimer":"حدود مهمة للنموذج","disclaimer_text":"هذا نموذج تعليمي وليس جهازًا طبيًا أو تشخيصًا. تحتوي بيانات التدريب البالغ عددها 768 سجلًا على نساء من أصول بيما بعمر 21 عامًا فأكثر. النسبة مُعايرة لهذه البيانات المحدودة، ولا تمثل احتمالًا شخصيًا أو توقعًا مستقبليًا مثبتًا لباقي الفئات السكانية. ناقش أي مخاوف صحية مع مختص مؤهل. وتصنيفات منخفض/متوسط/مرتفع حدود عرض توضيحية وليست حدودًا طبية.",
"data_note":"تحتوي البيانات الأصلية على قياس الجلوكوز بعد ساعتين من اختبار تحمّل الجلوكوز، وليس سكر الصيام. تُعامل القيم الصفرية للجلوكوز والضغط وسُمك الجلد والإنسولين وBMI كقيم مفقودة ويُعوّض عنها أثناء التدريب.",
"footer":"لا يحفظ التطبيق البيانات الصحية التي تدخلها في قاعدة بيانات.","records":"سجلًا","train":"تدريب","heldout":"اختبار منفصل","comparison":"مقارنة النماذج","error":"تعذر تحميل النموذج. تأكد من وجود data/diabetes.csv وتثبيت المكتبات المطلوبة.","unknown_help":"اترك القياس غير متوفر؛ سيعوّض النموذج عنه بوسيط بيانات التدريب.","inputs":"المدخلات المستخدمة في هذا التقدير","not_available":"غير متوفر"
}}

if "language" not in st.session_state: st.session_state.language = "en"
if "page" not in st.session_state: st.session_state.page = "input"
if "assessment" not in st.session_state: st.session_state.assessment = None
_, language_col = st.columns([5,1])
with language_col:
    language = st.selectbox("Language / اللغة", ["en","ar"], index=0 if st.session_state.language=="en" else 1, format_func=lambda x: "English" if x=="en" else "العربية", label_visibility="collapsed")
st.session_state.language = language
t = T[language]
rtl = "rtl" if language=="ar" else "ltr"
st.markdown(f'<div class="hero" dir="{rtl}"><div class="eyebrow">{t["eyebrow"]}</div><h1>{t["title"]}</h1><p>{t["subtitle"]}</p></div>', unsafe_allow_html=True)

@st.cache_resource(show_spinner="Preparing models..." if language=="en" else "جارٍ تجهيز النماذج...")
def get_bundle():
    return train_and_evaluate(DATA_PATH)

try:
    bundle = get_bundle()
except Exception as exc:
    st.error(t["error"]); st.exception(exc); st.stop()

c1,c2 = st.columns(2)
with c1:
    if st.button("01 · "+t["input"], use_container_width=True):
        st.session_state.page="input"; st.rerun()
with c2:
    if st.button("02 · "+t["results"], use_container_width=True, disabled=st.session_state.assessment is None):
        st.session_state.page="results"; st.rerun()

if st.session_state.page=="input":
    st.markdown("### "+t["input"]); st.caption(t["intro"])
    demos=[t["manual"],t["low_demo"],t["mid_demo"],t["high_demo"]]
    choice=st.selectbox(t["demo"],demos)
    examples={
      t["low_demo"]:{"Pregnancies":1,"Glucose":92,"BloodPressure":68,"SkinThickness":24,"Insulin":90,"BMI":23.5,"DiabetesPedigreeFunction":.20,"Age":24},
      t["mid_demo"]:{"Pregnancies":3,"Glucose":125,"BloodPressure":76,"SkinThickness":29,"Insulin":130,"BMI":31.0,"DiabetesPedigreeFunction":.55,"Age":35},
      t["high_demo"]:{"Pregnancies":7,"Glucose":175,"BloodPressure":88,"SkinThickness":38,"Insulin":210,"BMI":39.0,"DiabetesPedigreeFunction":1.10,"Age":48},
    }
    d=examples.get(choice,{"Pregnancies":1,"Glucose":110,"BloodPressure":70,"SkinThickness":25,"Insulin":100,"BMI":27.0,"DiabetesPedigreeFunction":.40,"Age":30})
    with st.form("health_inputs"):
      left,right=st.columns(2)
      with left:
        preg=st.number_input(t["preg"],0,20,int(d["Pregnancies"]),key=f"preg_{choice}")
        glucose=st.number_input(t["glucose"],1.0,300.0,float(d["Glucose"]),key=f"glucose_{choice}")
        bp=st.number_input(t["bp"],1.0,150.0,float(d["BloodPressure"]),key=f"bp_{choice}")
        skin_missing=st.checkbox(t["unknown"]+" — "+t["skin"],key=f"skin_missing_{choice}")
        skin=st.number_input(t["skin"],1.0,100.0,float(d["SkinThickness"]),key=f"skin_{choice}",disabled=skin_missing)
      with right:
        age=st.number_input(t["age"],21,100,int(d["Age"]),key=f"age_{choice}")
        bmi=st.number_input(t["bmi"],10.0,70.0,float(d["BMI"]),key=f"bmi_{choice}")
        insulin_missing=st.checkbox(t["unknown"]+" — "+t["insulin"],key=f"insulin_missing_{choice}")
        insulin=st.number_input(t["insulin"],1.0,900.0,float(d["Insulin"]),key=f"insulin_{choice}",disabled=insulin_missing)
        pedigree=st.number_input(t["pedigree"],0.0,3.0,float(d["DiabetesPedigreeFunction"]),step=.01,key=f"pedigree_{choice}",help=t["pedigree_help"])
      submitted=st.form_submit_button(t["analyze"],use_container_width=True,type="primary")
    st.caption(t["data_note"])
    if submitted:
      values={"Pregnancies":preg,"Glucose":glucose,"BloodPressure":bp,"SkinThickness":None if skin_missing else skin,"Insulin":None if insulin_missing else insulin,"BMI":bmi,"DiabetesPedigreeFunction":pedigree,"Age":age}
      try:
        probability=predict_probability(bundle,values); band,_=risk_band(probability)
        st.session_state.assessment={"values":values,"probability":probability,"band":band}
        st.session_state.page="results"; st.rerun()
      except Exception as exc: st.error(str(exc))
else:
    result=st.session_state.assessment
    if result is None: st.info(t["intro"]); st.stop()
    band=result["band"]; probability=result["probability"]; color={"low":"#347B5B","moderate":"#B17A24","high":"#B94E3E"}[band]
    st.markdown("### "+t["results"])
    st.markdown(f'<div class="risk" dir="{rtl}"><div style="color:#718079">{t["estimated"]}</div><div class="risk-number" style="color:{color}">{probability*100:.1f}%</div><div style="display:inline-block;background:{color}18;color:{color};padding:.35rem .75rem;border-radius:99px;font-weight:700;margin:.5rem 0">{t[band]}</div><p>{t[band+"_sentence"]}</p></div>',unsafe_allow_html=True)
    st.markdown("### "+t["advice"])
    for item in recommendations(band,language):
      with st.container(border=True):
        st.markdown("**"+item["title"]+"**"); st.write(item["message"])
    st.markdown("### "+t["inputs"])
    values=result["values"]; cols=st.columns(2)
    labels_ar={"Pregnancies":"عدد مرات الحمل","Glucose":"جلوكوز بعد ساعتين","BloodPressure":"ضغط الدم الانبساطي","SkinThickness":"سُمك ثنية الجلد","Insulin":"الإنسولين بعد ساعتين","BMI":"مؤشر كتلة الجسم","DiabetesPedigreeFunction":"مؤشر التاريخ العائلي","Age":"العمر"}
    for i,feature in enumerate(FEATURES):
      value=values[feature]
      shown=t["not_available"] if value is None else str(value)
      cols[i%2].metric(labels_ar[feature] if language=="ar" else FEATURE_LABELS[feature],shown)
    st.markdown("### "+t["model"])
    st.write("**"+t["selected"]+":** "+bundle["model_name"])
    st.caption(f'{bundle["rows"]} {t["records"]} · {bundle["train_rows"]} {t["train"]} / {bundle["test_rows"]} {t["heldout"]}' if language=="ar" else f'{bundle["rows"]} records · {bundle["train_rows"]} train / {bundle["test_rows"]} held-out test')
    st.markdown("**"+t["metrics"]+"**")
    metric_list=[("accuracy",t["accuracy"]),("precision",t["precision"]),("recall",t["recall"]),("f1",t["f1"]),("roc_auc",t["auc"])]
    metric_cols=st.columns(5)
    for col,(key,label) in zip(metric_cols,metric_list): col.metric(label,f'{bundle["metrics"][key]*100:.1f}%')
    with st.expander(t["comparison"] if language=="ar" else "Model comparison"):
      for row in bundle["comparisons"]: st.write(f'{row["model"]} — CV ROC-AUC: {row["cv_roc_auc"]:.3f}')
    st.warning(t["disclaimer_text"]); st.caption(t["data_note"])
    if st.button(t["back"],use_container_width=True): st.session_state.page="input"; st.rerun()

st.divider(); st.caption(t["footer"])
