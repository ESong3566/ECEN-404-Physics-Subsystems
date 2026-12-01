/* Explicit local training demo, also usable by the preserved slide exports. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  if (!$('demo-run-form')) return;
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const finite = v => typeof v === 'number' && Number.isFinite(v);
  const terminal = j => ['completed','failed','cancelled','saved'].includes(j?.status);
  const fields = ['nrmse_pct','r2','peak_error_pct','rms_error_pct','phase_lag_ns'];
  const headers = ['NRMSE (%)','R²','Peak error (%)','RMS error (%)','Onset lag (ns)','MFLOP / prediction'];
  const state = {bootstrap:null, connected:false, busy:false, posting:false, removing:false, polling:false,
    job:null, jobs:[], saved:[], selected:null, resultStudy:null, loadingStudy:null, results:null,
    costPending:false, costCompleted:0, profileRequested:new Set(), sequence:0, jobsSequence:0, timer:null};
  const storageKey = 'pinn-demo-selected-job';
  try { state.selected = sessionStorage.getItem(storageKey); } catch (_) { /* Storage is optional. */ }

  function message(id,text,error=false) { $(id).textContent=text; $(id).classList.toggle('run-error',error); }
  function updateControls() {
    $('demo-run-fields').disabled=!state.connected || state.busy || state.posting || state.removing;
    $('demo-start').textContent=state.posting?'Starting…':state.busy?'Training in progress':'Run all 21 folds';
    $('demo-reconnect').hidden=state.connected;
    if($('demo-remove')) {
      $('demo-remove').disabled=!state.connected || !state.job || !terminal(state.job) || state.posting || state.removing || state.costPending;
      $('demo-remove').textContent=state.removing?'Removing…':'Remove run';
    }
    if(state.removing) $('demo-job').disabled=true;
  }
  async function api(path,options={}) {
    const headers={...options.headers};
    if(options.method==='POST') Object.assign(headers,{'Content-Type':'application/json','X-CSRF-Token':state.bootstrap?.csrf_token || ''});
    const controller=new AbortController(), timeout=setTimeout(()=>controller.abort(),20000);
    try {
      const response=await fetch(path,{...options,headers,cache:'no-store',signal:controller.signal});
      const value=await response.json();
      if(!response.ok) throw new Error(value.error || `Local request failed (${response.status}).`);
      return value;
    } catch(error) {
      if(error.name==='AbortError') throw new Error('The local server did not respond in time. Reconnect to check the run before starting another.');
      throw error;
    } finally { clearTimeout(timeout); }
  }
  function selectJob(id) {
    if(state.selected!==id) {
      state.sequence++; state.results=null; state.resultStudy=null; state.loadingStudy=null;
      state.costPending=false; state.costCompleted=0;
      $('demo-results').hidden=true;
      $('demo-result-table').innerHTML=''; $('demo-result-scope').textContent='';
      $('demo-retry-results').hidden=true; $('demo-download').disabled=true;
      state.job=null; $('demo-cancel').hidden=true; $('demo-log-details').hidden=true;
      $('demo-fold-grid').innerHTML=''; $('demo-progress').value=0;
      $('demo-fold-count').textContent=id?'Loading selected run…':'Ready for 21-fold LOOCV';
      $('demo-elapsed').textContent=''; $('demo-phase').textContent='';
      message('demo-message','');
    }
    state.selected=id;
    try { if(id) sessionStorage.setItem(storageKey,id); else sessionStorage.removeItem(storageKey); } catch (_) {}
    updateControls();
  }
  function duration(seconds) {
    const s=Math.max(0,Math.floor(seconds || 0));
    return `${Math.floor(s/60)}m ${s%60}s`;
  }
  function renderJob(job) {
    state.job=job;
    const p=job.progress, folds=p.folds || [], done=p.completed_folds || 0, frozen=folds.filter(f=>f.status==='frozen').length;
    const verified=state.resultStudy===job.study && state.results?.every(r=>!r.error);
    $('demo-fold-grid').hidden=Boolean(verified);
    $('demo-fold-count').textContent=verified?'21 / 21 LOOCV results ready':job.saved?'Saved 21-fold run':`${done} / ${p.total_folds} LOOCV folds trained`;
    $('demo-elapsed').textContent=job.saved?'Saved results':duration(job.elapsed_s);
    $('demo-progress').max=p.total_folds;
    $('demo-progress').value=job.saved?(verified?21:0):done;
    $('demo-cancel').hidden=terminal(job);
    $('demo-cancel').disabled=job.status==='cancelling';
    let phase=done===p.total_folds?`Preparing predictions and scores · ${frozen} / ${p.total_folds} predictions frozen`:'Preparing inputs and training · awaiting saved updates';
    if(folds.some(f=>f.history?.length) && done<p.total_folds) phase=`Training · ${p.epochs} update${p.epochs===1?'':'s'} per fold`;
    if(job.status==='completed' || job.saved) phase=verified?'Finished · all 21 frozen predictions verified':state.results?'Finished with unavailable result rows; see table.':job.saved?'Verifying saved held-out results…':'Training finished · verifying all held-out results…';
    if(verified && state.costPending) phase=`Calculating MFLOP · ${state.costCompleted} / 21 predictions profiled`;
    if(job.status==='failed') phase=job.error || 'Workflow failed. Inspect the preserved log.';
    if(job.status==='cancelled') phase='Cancelled · partial artifacts remain saved.';
    if(job.status==='cancelling') phase='Stopping the owned training processes…';
    message('demo-phase',phase,job.status==='failed');
    $('demo-fold-grid').innerHTML=job.saved?'':folds.map(f=>{
      const ready=state.results?.find(r=>r.shot_id===f.shot_id && !r.error);
      const status=ready?'ready':f.status;
      const label=ready?'Scored':status==='waiting'?'Queued / preparing':status==='frozen'?'Frozen':status==='trained'?'Trained':status==='cancelled'?'Cancelled':`${f.epoch} / ${p.epochs} updates`;
      return `<div class="fold-tile ${esc(status)}"><b>${esc(f.shot_id.replace(/^shot/,''))}</b><span>${esc(label)}</span></div>`;
    }).join('');
    $('demo-log-details').hidden=Boolean(job.saved);
    $('demo-log').textContent=job.log_tail || 'Awaiting log output…';
  }
  async function refreshJobs() {
    if(state.removing) return;
    const request=++state.jobsSequence;
    const reply=await api('/api/jobs');
    if(request!==state.jobsSequence) return;
    state.jobs=reply.jobs || [];
    const active=state.jobs.find(j=>!terminal(j));
    state.busy=Boolean(active);
    const live=state.jobs.filter(j=>j.model==='current_pinn' && j.progress?.total_folds===21);
    const jobs=[...live,...state.saved.filter(s=>!live.some(j=>j.study===s.study))];
    if(!jobs.some(j=>j.id===state.selected)) selectJob(jobs.find(j=>!terminal(j))?.id || jobs.find(j=>j.study.startsWith('demo_pinn_'))?.id || null);
    const picker=$('demo-job'), options=jobs.length?'<option value="">Choose a run…</option>'+jobs.map(j=>`<option value="${esc(j.id)}">${esc(j.study)} · ${esc(j.status)}</option>`).join(''):'<option value="">No runs yet</option>';
    if(picker.innerHTML!==options) picker.innerHTML=options;
    picker.value=state.selected || ''; picker.disabled=!jobs.length;
    const job=jobs.find(j=>j.id===state.selected);
    if(job) {
      renderJob(job);
      if((job.saved || (job.status==='completed' && job.returncode===0)) && (state.resultStudy!==job.study || state.costPending) && state.loadingStudy!==job.study) await loadResults(job,state.costPending);
    }
    if(active && active.id!==state.selected) message('demo-message',`Another run is active: ${active.study}. Wait for it to finish before starting this demo.`);
    updateControls();
  }
  function number(v,index) {
    if(!finite(v)) return 'N/A';
    return Math.abs(v)>=1e6?v.toExponential(2):v.toFixed(index===1 || index===5?3:2);
  }
  function renderResults(summary,rows) {
    const values=rows.map(r=>fields.map(key=>r.metric?.[key]));
    const counts=fields.map((_,j)=>values.filter(v=>finite(v[j])).length);
    const means=counts.map((n,j)=>n?values.reduce((sum,v)=>sum+(finite(v[j])?v[j]:0),0)/n:null);
    const good=rows.filter(r=>!r.error).length;
    const costs=rows.filter(r=>finite(r.inference_mflop)), costMean=costs.length?costs.reduce((sum,r)=>sum+r.inference_mflop,0)/costs.length:null;
    const costCell=row=>finite(row.inference_mflop)?number(row.inference_mflop,5):row.cost_status==='profiling'?'Profiling…':'N/A';
    $('demo-results').hidden=false;
    $('demo-result-scope').textContent=`${summary.hidden} neurons × ${summary.depth} layers · ${summary.epochs} updates`;
    $('demo-result-table').innerHTML=`<table><thead><tr><th>Shot</th>${headers.map((h,j)=>`<th${j===5?' title="Covered inference estimate: 4,096 requested times, −0.2 to 1 µs. Includes supported neural and internal-circuit arithmetic; not total FLOPs or runtime."':''}>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map((r,i)=>`<tr><th>${esc(r.shot_id.replace(/^shot/,''))}${r.error?`<small class="run-error">${esc(r.error)}</small>`:''}</th>${values[i].map((v,j)=>`<td title="${esc(r.metric?.metric_status?.[fields[j]] || (r.error?'Unavailable result':''))}">${number(v,j)}</td>`).join('')}<td title="${esc(r.cost_error || r.cost_status)}">${costCell(r)}</td></tr>`).join('')}</tbody><tfoot><tr><th>Mean</th>${means.map((v,j)=>`<td title="${counts[j]} of 21 available">${number(v,j)}</td>`).join('')}<td title="${costs.length} of 21 available">${state.costPending?'Profiling…':number(costMean,5)}</td></tr></tfoot></table>`;
    $('demo-retry-results').hidden=good===21 && (costs.length===21 || state.costPending);
    message('demo-message',good!==21?`${21-good} result rows could not be verified. Retry or inspect the log.`:summary.cost_status==='failed'?'MFLOP calculation failed. Retry to calculate the missing values.':'',good!==21 || summary.cost_status==='failed');
  }
  async function loadResults(job,force=false,retryCost=false) {
    if(state.loadingStudy===job.study || (!force && state.resultStudy===job.study)) return;
    state.loadingStudy=job.study;
    const sequence=state.sequence;
    try {
      const summary=await api('/api/studies/'+encodeURIComponent(job.study)+'/scores');
      const ids=summary.shots;
      if(!summary.workflow_complete || summary.name!==job.study || summary.model_family!=='current_pinn' || summary.cohort_size!==21 || !Array.isArray(ids) || ids.length!==21 || new Set(ids).size!==21 || ids.some(id=>!job.progress.folds.some(f=>f.shot_id===id)) || !Array.isArray(summary.rows) || summary.rows.length!==21 || new Set(summary.rows.map(r=>r.shot_id)).size!==21 || summary.rows.some(r=>!ids.includes(r.shot_id))) throw new Error('The study does not yet contain the complete requested 21-shot result set.');
      const rows=ids.map(shot=>{
        const row=summary.rows.find(r=>r.shot_id===shot), metric=row.metrics?.first_event;
        const error=row.error || (metric?.policy_id!=='complete-pulse-or-onset-200ns-v1'?'First-response scores are unavailable.':null);
        return {shot_id:shot,metric:error?null:metric,error,
          inference_mflop:finite(row.inference_mflop) && row.inference_mflop>=0?row.inference_mflop:null,
          cost_status:row.cost_status || summary.cost_status || 'not_profiled',cost_error:row.cost_error || null};
      });
      if(sequence!==state.sequence) return;
      state.results=rows; state.resultStudy=job.study;
      state.costPending=summary.cost_status==='profiling'; state.costCompleted=rows.filter(r=>finite(r.inference_mflop)).length;
      renderResults(summary,rows); renderJob(job);
      if((summary.cost_status==='not_profiled' && (!state.profileRequested.has(job.study) || retryCost)) || (retryCost && summary.cost_status==='failed')) {
        state.profileRequested.add(job.study);
        state.costPending=true; updateControls();
        try {
          await api('/api/studies/'+encodeURIComponent(job.study)+'/profile',{method:'POST',body:'{}'});
          if(sequence!==state.sequence) return;
          renderJob(job);
        } catch(error) {
          if(sequence!==state.sequence) return;
          state.costPending=false;
          message('demo-message',`MFLOP calculation could not start: ${error.message}`,true);
          $('demo-retry-results').hidden=false;
        }
      }
    } catch(error) {
      if(sequence!==state.sequence) return;
      state.results=null; state.costPending=false;
      state.resultStudy=job.study;
      message('demo-message',`Results are not ready: ${error.message}`,true);
      $('demo-results').hidden=false;
      $('demo-result-table').innerHTML=''; $('demo-result-scope').textContent='No verified table is available for this run.';
      $('demo-retry-results').hidden=false;
      $('demo-download').disabled=true;
    } finally {
      if(sequence===state.sequence) {state.loadingStudy=null; $('demo-download').disabled=!state.results;updateControls();}
    }
  }
  async function start(event) {
    event.preventDefault();
    if(!state.connected || state.busy || state.posting || state.removing) return;
    const study='demo_pinn_'+new Date().toISOString().replace(/[-:.TZ]/g,'')+'_'+crypto.getRandomValues(new Uint32Array(1))[0].toString(16);
    const payload={model:'current_pinn',study};
    for(const key of ['hidden','depth','epochs','workers']) {
      const input=$('demo-'+key),value=Number(input.value);
      if(!Number.isInteger(value) || value<1 || value>Number(input.max)) {input.reportValidity();return;}
      payload[key]=value;
    }
    state.posting=true; updateControls(); message('demo-message','Starting a fresh 21-fold study…');
    try {
      const job=await api('/api/jobs',{method:'POST',body:JSON.stringify(payload)});
      state.jobsSequence++; // Ignore polls started before this job was accepted.
      selectJob(job.id); state.job=job; state.busy=!terminal(job);
      renderJob(job); message('demo-message',`Study: ${job.study}`);
      await refreshJobs();
    } catch(error) {
      message('demo-message',error.message,true);
      // Do not repeat a POST whose response was lost; discover any accepted job.
      try {await refreshJobs();} catch (_) {state.connected=false;}
    } finally {state.posting=false;updateControls();}
  }
  async function cancel() {
    if(!state.job || terminal(state.job)) return;
    $('demo-cancel').disabled=true;
    try {await api(`/api/jobs/${encodeURIComponent(state.job.id)}/cancel`,{method:'POST',body:'{}'});state.jobsSequence++;await refreshJobs();}
    catch(error) {message('demo-message',error.message,true);$('demo-cancel').disabled=false;}
  }
  async function refreshSaved() {
    const saved=await api('/api/studies');
    state.saved=(saved.studies || []).filter(s=>s.name.startsWith('demo_pinn_') && s.complete && s.model_family==='current_pinn' && s.cohort_size===21 && s.shots?.length===21).map(s=>({
      id:'saved:'+s.name,study:s.name,model:s.model_family,status:'saved',saved:true,
      progress:{total_folds:21,completed_folds:0,epochs:s.epochs,folds:s.shots.map(shot_id=>({shot_id,status:'saved'}))}
    }));
  }
  async function removeRun() {
    const job=state.job;
    if(!state.connected || !job || !terminal(job) || state.posting || state.removing || state.costPending) return;
    state.removing=true; state.jobsSequence++; updateControls();
    try {
      const reply=await api(`/api/jobs/${encodeURIComponent(job.id)}/hide`,{method:'POST',body:'{}'});
      if(reply.hidden!==true || reply.id!==job.id) throw new Error('The server did not confirm removal.');
      state.jobs=state.jobs.filter(j=>j.study!==job.study);
      state.saved=state.saved.filter(j=>j.study!==job.study);
      selectJob(null); state.removing=false;
      await refreshJobs();
      message('demo-message','Run removed from the list.');
    } catch(error) {
      // A lost POST response can still mean the run was hidden. Read the lists again.
      state.removing=false; state.jobsSequence++;
      try {await refreshSaved();await refreshJobs();} catch (_) {state.connected=false;}
      message('demo-message',`Could not confirm removal: ${error.message}`,true);
    } finally {state.removing=false;updateControls();}
  }
  async function connect() {
    const bootstrap=await api('/api/bootstrap');
    const shots=bootstrap.shots || [];
    if(!bootstrap.local_only || !bootstrap.csrf_token || shots.length!==21 || new Set(shots.map(s=>s.shot_id)).size!==21) throw new Error('This demo requires the configured 21-shot cohort. Check experimental_setup/experiments.csv and restart the server.');
    state.bootstrap=bootstrap; state.connected=true;
    for(const key of ['epochs','hidden','depth','workers']) {
      const maximum=bootstrap.capabilities?.['max_'+key];
      if(finite(maximum)) {const input=$('demo-'+key);input.max=maximum;if(Number(input.value)>maximum)input.value=maximum;}
    }
    $('demo-offline').hidden=true;
    if($('demo-connection-panel')) $('demo-connection-panel').hidden=true;
    if($('demo-workspace')) $('demo-workspace').hidden=true;
    message('demo-connection','');
    await refreshSaved();
    await refreshJobs(); updateControls();
  }
  async function poll(reconnect=false) {
    if(state.polling) return;
    clearTimeout(state.timer); state.polling=true;
    try {if(!state.connected || reconnect) await connect(); else await refreshJobs();}
    catch(error) {state.connected=false;if($('demo-connection-panel'))$('demo-connection-panel').hidden=false;message('demo-connection',`Connection unavailable: ${error.message} A running job may still be active.`,true);updateControls();}
    finally {state.polling=false;state.timer=setTimeout(()=>poll(),state.connected?2000:5000);}
  }
  function download() {
    if(!state.results) return;
    const quote=value=>'"'+String(value ?? '').replace(/"/g,'""')+'"';
    const lines=[['study','shot_id',...fields,'inference_mflop','cost_status','window_source','status']];
    for(const row of state.results) lines.push([state.resultStudy,row.shot_id,...fields.map(key=>finite(row.metric?.[key])?row.metric[key]:''),finite(row.inference_mflop)?row.inference_mflop:'',row.cost_status,row.metric?.window_source || '',row.error?'result_unavailable':row.metric.status]);
    const url=URL.createObjectURL(new Blob(['\ufeff'+lines.map(row=>row.map(quote).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
    const link=document.createElement('a');link.href=url;link.download=state.resultStudy+'_first_response.csv';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  $('demo-run-form').addEventListener('submit',start);
  $('demo-cancel').addEventListener('click',cancel);
  if($('demo-remove')) $('demo-remove').addEventListener('click',removeRun);
  $('demo-reconnect').addEventListener('click',()=>poll(true));
  $('demo-job').addEventListener('change',()=>{selectJob($('demo-job').value || null);poll();});
  $('demo-retry-results').addEventListener('click',()=>{if(state.job?.saved || (state.job?.status==='completed' && state.job.returncode===0)){state.profileRequested.delete(state.job.study);loadResults(state.job,true,true);}});
  $('demo-download').addEventListener('click',download);
  if(location.protocol!=='http:' || !['127.0.0.1','localhost'].includes(location.hostname)) {
    message('demo-connection','Live training needs the local web server. Start webgui and open its local address.');
    $('demo-offline').hidden=false;
    $('demo-reconnect').hidden=true;
    return;
  }
  poll();
})();
