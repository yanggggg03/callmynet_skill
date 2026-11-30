'use strict';
const $ = id => document.getElementById(id);
const S = {bundle:null, batch:null, filename:'', inputMode:'file', models:[], selected:new Set(), trainingActive:false, connected:false, readyModels:0, job:'idle', api:localStorage.getItem('callmynet-api') || '', busy:false};
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = (value, digits=2) => value === null || value === undefined ? '—' : Number(value).toFixed(digits);
function notice(message, kind='') { $('notice').textContent = message; $('notice').className = 'notice' + (kind ? ' '+kind : ''); }
function base() { return S.api.replace(/\/$/, ''); }
async function api(path, payload, blob=false) {
  const controller = new AbortController();
  const timeout = setTimeout(()=>controller.abort(), 800000);
  try {
    const response = await fetch(base()+path, {method:payload ? 'POST' : 'GET', headers:payload ? {'Content-Type':'application/json'} : {}, body:payload ? JSON.stringify(payload) : undefined, signal:controller.signal});
    if (!response.ok) {
      const error = await response.json().catch(()=>({error:'服务返回 '+response.status}));
      throw Error(error.error || '请求失败');
    }
    return blob ? response.blob() : response.json();
  } catch(error) {
    if (error.name === 'AbortError') throw Error('服务请求超时，请检查本地推理进程。');
    if (error instanceof TypeError) throw Error('无法连接推理服务。请启动本地服务并检查连接设置，或打开 http://127.0.0.1:8765/ 本地面板。');
    throw error;
  } finally { clearTimeout(timeout); }
}
async function health() {
  try {
    const health = await api('/api/health');
    const count = health.models.filter(m=>m.checkpoint_ready).length;
    S.connected=true;S.connectionError='';S.readyModels=count;S.models=health.models;
    if(typeof refreshModelSelection==='function')refreshModelSelection(health);
    $('connection').textContent = `本地服务已连接 · 权重 ${count}/${health.models.length}`;
    $('connection').className = 'connection ready';
    $('model-chips').innerHTML = health.models.map(m=>`<span class="${m.checkpoint_ready?'ready':''}">${escapeHTML(m.label)} ${m.checkpoint_ready?'✓':'待训练'}</span>`).join('');
    syncControls();return true;
  } catch(error) {
    S.connected=false;S.readyModels=0;S.connectionError=error.message;
    $('connection').textContent = '未连接本地服务'; $('connection').className = 'connection';syncControls();
    return false;
  }
}
function download(blob, filename) {
  const link = document.createElement('a'); link.href=URL.createObjectURL(blob); link.download=filename;
  link.click(); setTimeout(()=>URL.revokeObjectURL(link.href),5000);
}
async function upload(file) {
  if(file.size > 15_000_000) throw Error('单个文件请控制在15MB以内。');
  const encoded = await new Promise((resolve,reject)=>{
    const reader=new FileReader(); reader.onload=()=>resolve(reader.result.split(',')[1]);reader.onerror=()=>reject(Error('无法读取所选文件，请重新选择。'));reader.readAsDataURL(file);
  });
  return {filename:file.name,content_base64:encoded};
}
function selectedModels(){return S.models.filter(m=>S.selected.has(m.id));}
function syncControls(){
  const count=S.inputMode==='file'?(S.batch?.length||0):1;
  $('run').disabled=S.busy||!count||!S.connected||!selectedModels().length||selectedModels().some(m=>!m.checkpoint_ready)||S.trainingActive;
  $('run-label').textContent=S.job==='running'?'正在计算…':`开始计算${count?' · '+count+' 条':''}`;
  for(const id of ['input-file','unit','mode-file','mode-manual','clear-batch','mag','deg','connect'])$(id).disabled=S.busy;
  $('evaluation-model').disabled=S.busy;
  document.querySelectorAll('#inference-models input').forEach(input=>input.disabled=S.busy);
  $('upload-zone').classList.toggle('disabled',S.busy);
  let hint='文件校验通过后，即可开始计算。';
  if(S.job==='running')hint=`正在处理 ${count} 条工况，等待所选模型返回结果，请保持页面打开。`;
  else if(!S.connected)hint='请先启动本地推理服务，在右上角“连接设置”中连接。';
  else if(S.trainingActive)hint='正在训练，请等待结束或取消训练后计算。';
  else if(!selectedModels().length)hint='请先勾选参与预测的模型。';
  else if(selectedModels().some(m=>!m.checkpoint_ready))hint='所选模型尚无权重，请先训练并启用。';
  else if(count)hint=`${S.inputMode==='file'?'文件已就绪':'单条输入已就绪'}，点击“开始计算”运行 ${selectedModels().length} 个模型。`;
  $('run-hint').textContent=hint;
  $('job-state').textContent=({idle:S.inputMode==='file'?'等待上传':'单条输入',ready:'待处理',running:'正在处理',done:'处理完成',error:'处理失败'})[S.job];
  $('flow-input').className=count?'complete':'current';
  $('flow-results').className=S.bundle?.predictions?.length?'complete':count?'current':'';
}
function clearResults(message='上传并校验工况数据后，点击“开始计算”。'){
  S.bundle=null;S.job='idle';
  $('result-data').classList.add('hidden');$('result-empty').classList.remove('hidden');
  $('result-empty-title').textContent='尚无计算结果';$('result-empty-detail').textContent=message;
  $('result-mode').textContent='待运行';$('result-mode').className='badge';$('result-meta').textContent='';
  $('export').disabled=true;$('sample-select').innerHTML='';$('result-rows').innerHTML='';$('recommendation').innerHTML='';
}
function fileStatus(state,title,detail,file){
  $('upload-status').dataset.state=state;$('upload-status').setAttribute('aria-busy',state==='reading'?'true':'false');
  $('upload-icon').textContent=({idle:'—',reading:'↻',success:'✓',error:'!'})[state];
  $('upload-title').textContent=title;$('upload-detail').textContent=detail;
  $('input-summary').textContent=file?`${file.name} · ${file.size>=1024?(file.size/1024).toFixed(1)+' KB':file.size+' B'}`:'';
  $('clear-batch').classList.toggle('hidden',state==='idle');
  $('upload-label').textContent=state==='idle'?'选择文件':'更换文件';
}
function resetFile(detail='上传后将在此显示校验结果、有效条数及数据预览。'){
  S.batch=null;S.filename='';$('input-file').value='';$('input-preview').classList.add('hidden');$('preview-rows').innerHTML='';
  fileStatus('idle','尚未上传文件',detail);clearResults();syncControls();
}
async function acceptInputFile(file){
  if(!file||S.busy)return;
  await busy(async()=>{
    S.batch=null;S.filename='';clearResults('正在校验新上传的文件，之前的计算结果已清除。');
    $('input-preview').classList.add('hidden');$('preview-rows').innerHTML='';
    fileStatus('reading','正在上传并校验…','正在检查文件格式、字段和数值，请稍候。',file);
    try{
      if(!/\.(xlsx|csv)$/i.test(file.name))throw Error('仅支持 .xlsx 或 .csv 文件。');
      const payload=await upload(file);
      const response=await api('/api/read-input',{...payload,magnitude_unit:$('unit').value});
      if(!response.records?.length)throw Error('文件中没有可用的工况数据。');
      S.batch=response.records;S.filename=file.name;S.job='ready';
      fileStatus('success','上传成功 · 数据校验通过',`已识别 ${S.batch.length} 条有效工况 · 两列数值校验通过 · 尚未开始计算`,file);
      $('preview-caption').textContent=`数据预览 · 前 ${Math.min(5,S.batch.length)} 条 / 共 ${S.batch.length} 条`;
      $('preview-mag-header').textContent=$('unit').value==='db'?'初始 S11 / dB':'反射系数幅值 |Γ|';
      $('preview-rows').innerHTML=S.batch.slice(0,5).map((r,i)=>`<tr><td>${i+1}</td><td>${num(r.mag,6)}</td><td>${num(r.deg,4)}</td></tr>`).join('');
      $('input-preview').classList.remove('hidden');
      $('result-empty-detail').textContent=`${file.name} 已就绪。点击“开始计算”处理 ${S.batch.length} 条工况。`;
      notice(`上传成功：${file.name}，共 ${S.batch.length} 条工况，校验已通过。`,'success');
    }catch(error){
      S.batch=null;S.filename='';fileStatus('error','上传失败 · 文件未载入',`${error.message} 请检查后重新上传。`,file);
      $('result-empty-detail').textContent='文件未通过校验，请重新上传；本次不会使用先前的输入数据。';
      throw error;
    }finally{$('input-file').value='';}
  });
}
function setInputMode(mode){
  if(S.busy||S.inputMode===mode)return;
  S.inputMode=mode;resetFile();
  for(const name of ['file','manual']){$('mode-'+name).classList.toggle('active',name===mode);$('mode-'+name).setAttribute('aria-pressed',String(name===mode));}
  $('batch-input').classList.toggle('hidden',mode!=='file');$('manual-input').classList.toggle('hidden',mode!=='manual');
  notice(mode==='file'?'请选择待处理的 Excel 或 CSV 文件。':'单条输入模式：填写幅值和相位后开始计算。');syncControls();
}
function useBundle(bundle) {
  S.bundle=bundle;
  if(bundle.mode==='demo'){
    $('unit').value=bundle.magnitude_unit;
    if(!S.batch){$('mag').value=bundle.records[0].mag;$('deg').value=bundle.records[0].deg;}
  }
  $('sample-select').innerHTML=bundle.records.map(r=>`<option value="${escapeHTML(r.sample_id)}">${escapeHTML(r.sample_id)}</option>`).join('');
  $('result-empty').classList.add('hidden');$('result-data').classList.remove('hidden');$('export').disabled=false;
  $('result-mode').textContent=bundle.mode==='demo'?'合成示例':'模型推理';$('result-mode').className='badge '+(bundle.mode==='demo'?'demo':'success');
  $('run-id').textContent='RUN '+bundle.run_id;
  $('result-meta').textContent=`${S.filename||'单条输入'} · ${bundle.records.length} 条工况 · ${bundle.predictions.length} 个模型方案`;
  S.job='done';syncControls();
  notice(bundle.notice,bundle.mode==='demo'?'demo':'');
  renderResults();
}
function renderResults() {
  if(!S.bundle)return;
  const id=$('sample-select').value;
  const records=S.bundle.predictions.filter(r=>String(r.sample_id)===id);
  const provisional=S.bundle.estimated_recommendations.find(r=>String(r.sample_id)===id);
  const coefficient=records.find(r=>r.model_id===provisional.model_id);
  const title=(S.bundle.mode==='demo'?'示例 · ':'')+(coefficient.model_label || coefficient.model_id);
  const caption='预计匹配推荐 · 预计反射功率比最低';
  const detail=`L1 ${num(coefficient.L1)} ${coefficient.length_unit} · L2 ${num(coefficient.L2)} ${coefficient.length_unit}`;
  const coefficientMarkup=coefficient?`<div class="coefficient-output"><span>预计匹配后反射系数（线性幅值）</span><b>|Γ| = ${num(coefficient.estimated_matched_mag,5)}</b><span>相位 ∠Γ = ${num(coefficient.estimated_matched_deg)}° · 无量纲，非百分比</span></div>`:'';
  $('recommendation').innerHTML=`<span class="caption">${escapeHTML(caption)}</span><strong>${escapeHTML(title)}</strong>${coefficientMarkup}<p>${escapeHTML(detail)}</p>`;
  document.querySelectorAll('.length-unit').forEach(el=>el.textContent=records[0].length_unit==='deg'?'°':records[0].length_unit);
  $('result-rows').innerHTML=records.map(r=>`<tr class="${r.model_id===provisional.model_id?'best':''}"><td>${escapeHTML(r.model_label || r.model_id)}${r.outside_training_input_box?'<small>超出训练输入范围</small>':''}</td><td>${num(r.L1)}</td><td>${num(r.L2)}</td><td>${num(r.estimated_matched_mag,5)}</td><td>${num(r.estimated_matched_deg)}</td></tr>`).join('');
  $('result-note').textContent=S.bundle.mode==='demo'?'示例反射系数与动作均为预设值，不能用来判断所选网络的真实优劣。':'返回匹配后反射系数幅值|Γ|及相位，幅值是0～1的线性值，不是反射功率百分比。数值为统一响应代理预测，并非新调节后的实测；低幅值时相位对噪声敏感。';
}
// Small uncompressed ZIP/XLSX writer for the public GitHub Pages demo, offline-capable.
const utf8=new TextEncoder();
const xml=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[c]));
function crc32(bytes){let crc=0xffffffff;for(const byte of bytes){crc^=byte;for(let n=0;n<8;n++)crc=(crc>>>1)^((crc&1)?0xedb88320:0);}return (crc^0xffffffff)>>>0;}
function zipped(files){
  const parts=[],central=[];let offset=0,centralSize=0;
  for(const [filename,text] of files){const name=utf8.encode(filename),data=utf8.encode(text),crc=crc32(data);
    const local=new Uint8Array(30),v=new DataView(local.buffer);v.setUint32(0,0x04034b50,true);v.setUint16(4,20,true);v.setUint32(14,crc,true);v.setUint32(18,data.length,true);v.setUint32(22,data.length,true);v.setUint16(26,name.length,true);
    parts.push(local,name,data);
    const c=new Uint8Array(46),cv=new DataView(c.buffer);cv.setUint32(0,0x02014b50,true);cv.setUint16(4,20,true);cv.setUint16(6,20,true);cv.setUint32(16,crc,true);cv.setUint32(20,data.length,true);cv.setUint32(24,data.length,true);cv.setUint16(28,name.length,true);cv.setUint32(42,offset,true);central.push(c,name);offset+=30+name.length+data.length;centralSize+=46+name.length;
  }
  const end=new Uint8Array(22),ev=new DataView(end.buffer);ev.setUint32(0,0x06054b50,true);ev.setUint16(8,files.length,true);ev.setUint16(10,files.length,true);ev.setUint32(12,centralSize,true);ev.setUint32(16,offset,true);
  return new Blob([...parts,...central,end],{type:'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'});
}
function localWorkbook(sheets){
  const ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main',rel='http://schemas.openxmlformats.org/officeDocument/2006/relationships';
  const column=i=>{let out='';for(i++;i;i=Math.floor((i-1)/26))out=String.fromCharCode(65+(i-1)%26)+out;return out;};
  const files=[['_rels/.rels',`<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="${rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>`]];
  files.push(['[Content_Types].xml',`<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>${sheets.map((_,i)=>`<Override PartName="/xl/worksheets/sheet${i+1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>`).join('')}</Types>`]);
  files.push(['xl/workbook.xml',`<workbook xmlns="${ns}" xmlns:r="${rel}"><sheets>${sheets.map((s,i)=>`<sheet name="${xml(s.name)}" sheetId="${i+1}" r:id="rId${i+1}"/>`).join('')}</sheets></workbook>`]);
  files.push(['xl/_rels/workbook.xml.rels',`<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${sheets.map((_,i)=>`<Relationship Id="rId${i+1}" Type="${rel}/worksheet" Target="worksheets/sheet${i+1}.xml"/>`).join('')}</Relationships>`]);
  sheets.forEach((s,i)=>{const rows=[s.headers,...s.rows];files.push([`xl/worksheets/sheet${i+1}.xml`,`<worksheet xmlns="${ns}"><sheetData>${rows.map((row,r)=>`<row r="${r+1}">${row.map((value,c)=>{const address=column(c)+(r+1);if(typeof value==='number'&&Number.isFinite(value))return `<c r="${address}"><v>${value}</v></c>`;return `<c r="${address}" t="inlineStr"><is><t>${xml(typeof value==='object'?JSON.stringify(value):value)}</t></is></c>`;}).join('')}</row>`).join('')}</sheetData></worksheet>`]);});
  return zipped(files);
}
function exportLocally(){
  const b=S.bundle,headers=['sample_id','model_id','mag','deg','L1','L2','length_unit','estimated_matched_mag','estimated_matched_deg','estimated_matched_real','estimated_matched_imag','estimated_reflected_power_ratio','evaluator'];
  const sheet=(name,keys,rows)=>({name,headers:keys,rows:rows.map(r=>keys.map(k=>r[k]??''))});
  return localWorkbook([
    sheet('模型预测结果',headers,b.predictions),
    sheet('预计推荐',headers,b.estimated_recommendations),
    {name:'说明',headers:['项目','内容'],rows:[
      ['模式',b.mode],['run_id',b.run_id],['输入幅值单位',b.magnitude_unit],
      ['共用响应评估器',b.evaluation_model],['说明',b.notice]
    ]}
  ]);
}
async function busy(action){if(S.busy)return;S.busy=true;syncControls();if(typeof syncTrainingControls==='function')syncTrainingControls();try{await action();}catch(error){notice(error.message,'error');}finally{S.busy=false;syncControls();if(typeof syncTrainingControls==='function')syncTrainingControls();}}
$('settings-toggle').onclick=()=>$('settings').classList.toggle('hidden');$('api-url').value=S.api;
$('connect').onclick=()=>busy(async()=>{const address=$('api-url').value.trim().replace(/\/$/,'');if(address&&!/^https?:\/\//.test(address))throw Error('服务地址须以http://或https://开头');S.api=address;localStorage.setItem('callmynet-api',S.api);resetFile();S.selected.clear();T.selectedInitialized=false;if(await health()){notice('已连接本地服务。');pollTraining();}else throw Error('连接失败，请检查服务地址。');});
$('run').onclick=()=>busy(async()=>{
  if(S.inputMode==='file'&&!S.batch)throw Error('请先上传并校验工况数据文件。');
  if(!S.connected||!selectedModels().length||selectedModels().some(m=>!m.checkpoint_ready)||S.trainingActive)throw Error('请先连接本地服务，勾选已训练的模型，等待训练任务结束。');
  const records=S.inputMode==='file'?S.batch:[{mag:Number($('mag').value),deg:Number($('deg').value)}];
  if(S.inputMode==='manual'&&(!$('mag').value.trim()||!$('deg').value.trim()))throw Error('请填写幅值与相位。');
  clearResults();S.job='running';syncControls();
  $('result-mode').textContent='计算中';$('result-empty-title').textContent='正在比较所选模型';
  $('result-empty-detail').textContent=`正在处理 ${records.length} 条工况，结果将在全部计算完成后显示。`;
  notice(`正在处理 ${records.length} 条工况，运行所选网络并比较候选方案…`);
  try{useBundle(await api('/api/predict',{records,magnitude_unit:$('unit').value,model_ids:selectedModels().map(m=>m.id),evaluation_model:$('evaluation-model').value}));notice(`处理完成：${records.length} 条工况的模型结果已生成，可下载 Excel。`,'success');}
  catch(error){S.job='error';$('result-mode').textContent='计算失败';$('result-mode').className='badge error';$('result-empty-title').textContent='本次计算未完成';$('result-empty-detail').textContent=error.message;throw error;}
});
$('input-file').onchange=event=>acceptInputFile(event.target.files[0]);
$('clear-batch').onclick=()=>{if(S.busy)return;resetFile();notice('文件已移除，请重新上传待处理数据。');};
$('mode-file').onclick=()=>setInputMode('file');$('mode-manual').onclick=()=>setInputMode('manual');
$('unit').onchange=()=>{
  const hadFile=!!S.batch;
  resetFile(hadFile?'幅值单位已更改，请重新上传文件以校验新单位。':'上传后将在此显示校验结果、有效条数及数据预览。');
  $('unit-help').textContent=$('unit').value==='db'?'幅值为不大于 0 的 S11 dB 数值，相位单位为度。':'幅值为 0～1 的线性反射系数，相位单位为度。';
  notice(hadFile?'幅值单位已更改，请重新上传并校验文件。':'输入幅值单位已更新。');
};
for(const id of ['mag','deg'])$(id).oninput=()=>{clearResults('单条工况已修改，请重新开始计算。');syncControls();};
$('upload-zone').ondragover=event=>{event.preventDefault();if(!S.busy)$('upload-zone').classList.add('dragover');};
$('upload-zone').ondragleave=()=>$('upload-zone').classList.remove('dragover');
$('upload-zone').ondrop=event=>{event.preventDefault();$('upload-zone').classList.remove('dragover');if(S.busy)return;if(event.dataTransfer.files.length!==1){notice('每次请上传一个待处理文件。','error');return;}return acceptInputFile(event.dataTransfer.files[0]);};
$('sample-select').onchange=renderResults;
$('export').onclick=()=>busy(async()=>{if(!S.bundle)return;download(exportLocally(),(S.bundle.mode==='demo'?'DEMO_':'')+'matching_results.xlsx');});
$('input-template').onclick=()=>download(localWorkbook([{name:'input',headers:['mag0','deg0'],rows:[]}]),'prediction_template.xlsx');
syncControls();
