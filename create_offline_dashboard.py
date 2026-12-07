"""Xuất dashboard HTML độc lập (chạy offline, không cần Streamlit hoặc Internet).

Bản này KHÔNG phải tệp Power BI .pbix, chỉ bổ sung demo BI trên trình duyệt.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from plotly.offline.offline import get_plotlyjs

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
OUT=ROOT/'demo_offline_AQI.html'


def records(df):
    return json.loads(df.to_json(orient='records',date_format='iso',date_unit='s'))


def generate():
    hourly=pd.read_csv(RES/'hourly.csv',parse_dates=['datetime'],
                       usecols=['station','datetime','aqi_6','PM2.5','aqi_level'])
    hourly['day']=hourly.datetime.dt.floor('D')
    daily=(hourly.groupby(['station','day'],as_index=False)
           .agg(aqi_mean=('aqi_6','mean'),aqi_max=('aqi_6','max'),
                n_valid=('aqi_6','count'),pm25_mean=('PM2.5','mean'),
                high_hours=('aqi_6',lambda a:int((a>=151).sum()))))
    levels=(hourly.loc[hourly.aqi_6.notna()]
            .groupby(['station','aqi_level']).size().reset_index(name='n'))
    pred=pd.read_csv(RES/'predictions.csv',parse_dates=['target_time'],
                     usecols=['station','target_time','target','horizon','split','model','actual','predicted'])
    pred=pred[(pred.target=='aqi')&(pred.split=='test')]
    pred=(pred.sort_values('target_time').groupby(['station','horizon','model']).tail(180))
    pred['target_time']=pred.target_time.dt.strftime('%Y-%m-%d %H:%M')
    q=pd.read_csv(RES/'quality_by_station.csv')
    metr=pd.read_csv(RES/'metrics.csv')
    alerts=pd.read_csv(RES/'alerts.csv')
    imp=pd.read_csv(RES/'feature_importance.csv')
    ablation=pd.read_csv(RES/'validation_experiments.csv') if (RES/'validation_experiments.csv').exists() else pd.DataFrame()
    payload={
      'stations':sorted(hourly.station.unique().tolist()),
      'daily':records(daily),
      'levels':records(levels),
      'quality':records(q),
      'metrics':records(metr[(metr.target=='aqi')&(metr.split=='test')]),
      'alerts':records(alerts[alerts.split=='test']),
      'importance':records(imp[imp.target=='aqi']),
      'predictions':records(pred),
      'ablation':records(ablation),
    }
    script=get_plotlyjs()
    html=HTML_TEMPLATE.replace('/*INLINE_PLOTLY_JS*/',script).replace('/*INLINE_DATA_JSON*/',json.dumps(payload,ensure_ascii=False,separators=(',',':')))
    OUT.write_text(html,encoding='utf-8')
    print('Dashboard:',OUT, 'size MB',round(OUT.stat().st_size/1024**2,2), 'data rows',len(daily),len(pred))

HTML_TEMPLATE=r'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CT255 | AQI Beijing – Dashboard BI Offline</title>
<style>
:root{--ink:#16253c;--muted:#586a83;--navy:#123969;--blue:#2461a4;--teal:#007f83;--bg:#f3f7fc;--card:#fff;--stroke:#dce6f2}
*{box-sizing:border-box} body{margin:0;font:15px/1.55 system-ui,-apple-system,"Segoe UI",Arial,sans-serif;background:var(--bg);color:var(--ink)}
header{background:linear-gradient(105deg,#0e3465,#126c80);color:white;padding:26px max(calc((100vw - 1400px)/2),30px);box-shadow:0 2px 9px #112f502a}
header h1{margin:0;font-size:clamp(22px,2.4vw,31px);line-height:1.2}header p{margin:8px 0 0;color:#d9edf7;font-size:14px}
main{max-width:1420px;margin:22px auto;padding:0 18px 40px}.controls{display:flex;gap:16px;align-items:center;flex-wrap:wrap;padding:18px;background:#fff;border:1px solid var(--stroke);border-radius:16px;margin-bottom:17px}
.controls label{display:grid;gap:4px;font-weight:600;font-size:13px}.controls select{padding:9px 12px;min-width:160px;border-radius:9px;border:1px solid #b8c8db;background:#fff;color:#183d65;font-size:14px}
.tabs{display:flex;gap:6px;flex-wrap:wrap;border-bottom:1px solid #c9d8e6;margin:16px 0 18px}.tabs button{border:0;background:transparent;color:#50617b;padding:12px 16px;font-size:15px;font-weight:600;cursor:pointer;border-radius:10px 10px 0 0}.tabs button.active{background:#deeff6;color:#0e5173;border-bottom:3px solid #0a8792}
.tab{display:none}.tab.active{display:block}.grid{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:16px}.card{grid-column:span 6;background:var(--card);border:1px solid var(--stroke);border-radius:15px;padding:17px;box-shadow:0 1px 6px #153c5d0d;min-width:0}.wide{grid-column:span 12}.quarter{grid-column:span 3}
h2{font-size:19px;margin:2px 0 14px}h3{font-size:16px;margin:0 0 6px}.sub{color:var(--muted);font-size:13px}.kpi{font-size:28px;color:var(--navy);font-weight:750;line-height:1.4}.kpi-caption{font-size:13px;color:var(--muted)}.chart{width:100%;height:365px}.smallchart{height:320px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;border-bottom:1px solid var(--stroke);padding:9px 10px}th{background:#eff6fb;color:#1c496c;white-space:nowrap}td.num{text-align:right;font-variant-numeric:tabular-nums}.scroll{overflow:auto}.note{padding:13px 16px;background:#eaf4fb;border-left:4px solid #2383a3;border-radius:8px;color:#38556b;font-size:14px;margin:16px 0}
.foot{color:#667487;font-size:13px;padding:12px 2px}.pill{font-size:12px;background:#e7f5ef;color:#006942;padding:3px 9px;border-radius:50px;font-weight:650}.buttons{display:flex;gap:10px}button.export{border:1px solid #bfd3e4;background:white;color:#17496e;border-radius:8px;padding:9px 13px;cursor:pointer}
@media(max-width:900px){.quarter{grid-column:span 6}}@media(max-width:650px){.card,.quarter{grid-column:span 12}header{padding:22px}.controls{display:grid;grid-template-columns:1fr 1fr}.controls select{min-width:0;width:100%}}
</style><script>/*INLINE_PLOTLY_JS*/</script></head><body>
<header><h1>CT255 | Giám sát, phân tích và dự báo AQI</h1><p>Beijing Multi-Site Air Quality (2013–2017) · Dữ liệu lịch sử · Dashboard BI chạy offline · 12 trạm</p></header>
<main><div class="note"><strong>Lưu ý khoa học:</strong> Chỉ số AQI nghiên cứu dựa trên VN_AQI (Quyết định 1459/QĐ-TCMT) với sáu thành phần hợp lệ. Đây không phải AQI chính thức hay hệ thống cảm biến thời gian thực. Dự báo từ cấu hình demo (35.000 mẫu train).</div>
<div class="controls"><label>Trạm quan trắc<select id="station"></select></label><label>Khoảng dự báo<select id="horizon"><option value="1">+1 giờ</option><option value="6">+6 giờ</option></select></label><label>Mô hình<select id="model"><option>RandomForest</option><option>XGBoost</option><option>Persistence</option><option>SeasonalNaive</option></select></label><div style="flex:1"></div><button class="export" onclick="downloadMetrics()">Xuất bảng metric CSV</button></div>
<nav class="tabs"><button data-tab="overview" class="active">Tổng quan</button><button data-tab="quality">Chất lượng dữ liệu</button><button data-tab="forecast">Dự báo & đánh giá</button><button data-tab="alerts">Cảnh báo</button><button data-tab="experiments">Thực nghiệm validation</button></nav>
<section id="overview" class="tab active"><div class="grid">
<div class="card quarter"><div class="kpi-caption">AQI trung bình mô tả</div><div id="kpi-mean" class="kpi">—</div><div class="sub">Giờ AQI sáu thành phần hợp lệ</div></div>
<div class="card quarter"><div class="kpi-caption">AQI tối đa</div><div id="kpi-max" class="kpi">—</div></div>
<div class="card quarter"><div class="kpi-caption">Tỷ lệ AQI ≥151</div><div id="kpi-high" class="kpi">—</div></div>
<div class="card quarter"><div class="kpi-caption">Giờ quan trắc đầy đủ sáu giá trị đo</div><div id="kpi-valid" class="kpi">—</div></div>
<div class="card wide"><h3>Diễn biến AQI trung bình theo ngày</h3><div id="daily-chart" class="chart"></div></div>
<div class="card"><h3>Phân bố mức AQI</h3><div id="level-chart" class="smallchart"></div></div>
<div class="card"><h3>PM2.5 trung bình theo ngày</h3><div id="pm25-chart" class="smallchart"></div></div>
</div></section>
<section id="quality" class="tab"><div class="grid"><div class="card"><h3>Tỷ lệ thiếu của sáu chất</h3><div id="missing-chart" class="chart"></div></div><div class="card"><h3>Chỉ số kiểm tra chất lượng</h3><div id="quality-table" class="scroll"></div><p class="sub">Giá trị PM2.5 lớn hơn PM10 được gắn cờ, không tự động điều chỉnh.</p></div></div></section>
<section id="forecast" class="tab"><div class="grid"><div class="card wide"><h3>So sánh mô hình trên tập test <span class="pill">Test – cùng mẫu</span></h3><div id="metrics-table" class="scroll"></div></div>
<div class="card wide"><h3>AQI thực tế và dự báo ở các thời điểm kiểm thử gần cuối</h3><div id="prediction-chart" class="chart"></div><div class="sub">Biểu đồ chỉ hiển thị tối đa 180 bản ghi kiểm thử gần cuối của trạm đã chọn, không đại diện toàn bộ tập test. Bảng metric được tính trên toàn bộ tập test.</div></div>
<div class="card wide"><h3>Tầm quan trọng đặc trưng (XGBoost / Random Forest)</h3><div id="importance-chart" class="chart"></div></div></div></section>
<section id="alerts" class="tab"><div class="grid"><div class="card"><h3>Ma trận nhầm lẫn tại AQI ≥151</h3><div id="matrix-chart" class="chart"></div></div><div class="card"><h3>Precision · Recall · F1</h3><div id="alert-table" class="scroll"></div><p class="sub">Ma trận được tính trên toàn bộ 12 trạm ở tập test cho mô hình và horizon đã chọn. Ngưỡng là mức Xấu trở lên.</p></div></div></section>
<section id="experiments" class="tab"><div class="grid"><div class="card wide"><h3>So sánh look-back trên validation</h3><div id="lookback-chart" class="chart"></div><div class="sub">So sánh 6/12/24 giờ sử dụng cùng các thời điểm, cùng mô hình XGBoost cấu hình cố định. Không dùng tập test để chọn.</div></div><div class="card wide"><h3>Thử nghiệm loại đặc trưng</h3><div id="ablation-table" class="scroll"></div></div></div></section>
<div class="foot">Nguồn: Beijing Multi-Site Air Quality, UCI Machine Learning Repository, doi:10.24432/C5RK5G. Giá trị dự báo, biểu đồ và độ đo trong tài liệu này xuất từ chương trình CT255. Dashboard HTML độc lập; không thay thế tệp Power BI .pbix.</div></main>
<script>const D=/*INLINE_DATA_JSON*/;
const $=id=>document.getElementById(id), number=x=>Number.isFinite(Number(x))?Number(x):NaN;
const fmt=(x,d=1)=>Number.isFinite(number(x))?number(x).toLocaleString('vi-VN',{minimumFractionDigits:d,maximumFractionDigits:d}):'—';
let activeTab='overview';
const levOrder=['Tốt','Trung bình','Kém','Xấu','Rất xấu','Nguy hại'];const levColors=['#20a05e','#ecc536','#ed8c32','#e84d4a','#9250b1','#7b2837'];
const chartLayout=(yTitle='')=>({margin:{l:55,r:20,t:25,b:56},paper_bgcolor:'white',plot_bgcolor:'white',font:{family:'Arial, sans-serif',color:'#33445b'},xaxis:{gridcolor:'#e8edf3',automargin:true},yaxis:{gridcolor:'#e8edf3',title:yTitle,automargin:true},legend:{orientation:'h',y:1.12},hovermode:'x unified'});
const plot=(id,traces,layout)=>Plotly.react(id,traces,layout,{responsive:true,displaylogo:false});
const table=(headers,rows)=>'<table><thead><tr>'+headers.map(h=>`<th>${h}</th>`).join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map((c,i)=>`<td ${i&&typeof c==='number'?'class="num"':''}>${c??'—'}</td>`).join('')+'</tr>').join('')+'</tbody></table>';
function render(){const s=$('station').value,h=+$('horizon').value,m=$('model').value;
let days=D.daily.filter(x=>x.station===s);let lvl=D.levels.filter(x=>x.station===s);let q=D.quality.find(x=>x.station===s)||{};
let val=days.reduce((a,x)=>a+number(x.n_valid),0);let high=days.reduce((a,x)=>a+number(x.high_hours),0);let weighted=days.reduce((a,x)=>a+number(x.aqi_mean||0)*number(x.n_valid),0);let mx=Math.max(...days.map(x=>x.aqi_max===null?0:Number(x.aqi_max)));
$('kpi-mean').textContent=fmt(weighted/val);$('kpi-max').textContent=fmt(mx,0);$('kpi-high').textContent=fmt(high*100/val)+'%';$('kpi-valid').textContent=fmt(q.raw6_complete,0);
if(activeTab==='overview'){
 plot('daily-chart',[{x:days.map(x=>x.day),y:days.map(x=>x.aqi_mean),type:'scatter',mode:'lines',name:'AQI trung bình',line:{color:'#1869a4',width:1.8}}],chartLayout('Điểm AQI'));
 plot('level-chart',[{x:levOrder,y:levOrder.map(k=>{let r=lvl.find(x=>x.aqi_level===k);return r?r.n:0}),type:'bar',marker:{color:levColors},name:'Số giờ'}],chartLayout('Giờ'));
 plot('pm25-chart',[{x:days.map(x=>x.day),y:days.map(x=>x.pm25_mean),mode:'lines',type:'scatter',name:'PM2.5',line:{color:'#12a191',width:1.8}}],chartLayout('µg/m³'));
}
if(activeTab==='quality'){
let pollutants=['PM2.5','PM10','SO2','NO2','CO','O3'];plot('missing-chart',[{x:pollutants,y:pollutants.map(x=>q['missing_rate_'+x]),type:'bar',marker:{color:'#1b86a5'},name:'Tỷ lệ thiếu'}],chartLayout('%'));
$('quality-table').innerHTML=table(['Chỉ tiêu','Giá trị'],[['Tổng giờ',fmt(q.rows,0)],['Giờ gốc đủ sáu chất',fmt(q.raw6_complete,0)],['Tỷ lệ đủ sáu chất',fmt(q.raw6_complete/q.rows*100)+'%'],['Giờ PM2.5 > PM10',fmt(q.pm25_gt_pm10,0)]]);
}
if(activeTab==='forecast'){
let met=D.metrics.filter(x=>x.horizon===h);$('metrics-table').innerHTML=table(['Mô hình','N test','MAE','RMSE','R²','Cải thiện MAE'],met.map(x=>[x.model,fmt(x.n,0),fmt(x.MAE,3),fmt(x.RMSE,3),fmt(x.R2,3),fmt(x.improvement_pct,1)+'%']));
let p=D.predictions.filter(x=>x.station===s&&x.horizon===h&&x.model===m);
let px=[],py=[],pz=[],previous=null; for(const r of p){let stamp=Date.parse(r.target_time.replace(' ','T')); if(previous!==null&&stamp-previous>3600000){px.push(new Date(previous+3600000).toISOString());py.push(null);pz.push(null)}px.push(r.target_time);py.push(r.actual);pz.push(r.predicted);previous=stamp}
plot('prediction-chart',[{x:px,y:py,name:'Thực tế',mode:'lines',connectgaps:false,line:{color:'#115a94',width:2}}, {x:px,y:pz,name:'Dự báo',mode:'lines',connectgaps:false,line:{color:'#e5912e',width:2}}],chartLayout('Điểm AQI'));
let imp=D.importance.filter(x=>x.model===m&&x.horizon===h).sort((a,b)=>b.importance-a.importance).slice(0,12).reverse();plot('importance-chart',[{x:imp.map(x=>x.importance),y:imp.map(x=>x.feature),type:'bar',orientation:'h',marker:{color:'#138e90'}}],chartLayout('Importance'));
}
if(activeTab==='alerts'){
let a=D.alerts.find(x=>x.horizon===h&&x.model===m);if(!a)return;
plot('matrix-chart',[{z:[[a.TN,a.FP],[a.FN,a.TP]],x:['Không cảnh báo','Cảnh báo'],y:['Thực tế không','Thực tế có'],type:'heatmap',colorscale:[[0,'#e4f1fc'],[1,'#1769ae']],text:[[a.TN,a.FP],[a.FN,a.TP]].map(r=>r.map(String)),texttemplate:'%{text}',textfont:{size:18},showscale:false}],{...chartLayout(''),yaxis:{autorange:'reversed',automargin:true}});
$('alert-table').innerHTML=table(['Chỉ tiêu','Giá trị'],[['TP',a.TP],['FP',a.FP],['FN',a.FN],['TN',a.TN],['Precision',fmt(a.Precision,3)],['Recall',fmt(a.Recall,3)],['F1',fmt(a.F1,3)]]);
}
if(activeTab==='experiments'){
let arr=D.ablation.filter(x=>x.feature_set==='day_and_environment').sort((a,b)=>a.lookback-b.lookback);plot('lookback-chart',[1,6].map((v,i)=>({x:arr.filter(x=>x.horizon===v).map(x=>x.lookback+' giờ'),y:arr.filter(x=>x.horizon===v).map(x=>x.MAE),type:'bar',name:'+'+v+' giờ',marker:{color:i?'#0d9e90':'#2269a3'}})),{...chartLayout('MAE (validation)'),barmode:'group'});
$('ablation-table').innerHTML=table(['Look-back','Nhóm đặc trưng','Horizon','N train','N val','MAE','RMSE'],D.ablation.map(x=>[x.lookback,x.feature_set,'+'+x.horizon,fmt(x.n_train,0),fmt(x.n_val,0),fmt(x.MAE,3),fmt(x.RMSE,3)]));
}
}
function downloadMetrics(){const arr=D.metrics;let header=['target','model','horizon','n','MAE','RMSE','R2','improvement_pct'];let s=[header.join(',')].concat(arr.map(row=>header.map(k=>row[k]).join(','))).join('\n');let a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+s],{type:'text/csv;charset=utf-8;'}));a.download='metrics_aqi_test.csv';a.click();URL.revokeObjectURL(a.href)}
D.stations.forEach(s=>{let opt=document.createElement('option');opt.textContent=s;opt.value=s;$('station').appendChild(opt)});$('station').value='Aotizhongxin';
$('station').addEventListener('change',render);$('horizon').addEventListener('change',render);$('model').addEventListener('change',render);
document.querySelectorAll('.tabs button').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('.tabs button').forEach(x=>x.classList.remove('active'));document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));b.classList.add('active');activeTab=b.dataset.tab;$(activeTab).classList.add('active');render()}));render();
</script></body></html>'''

if __name__=='__main__':generate()
