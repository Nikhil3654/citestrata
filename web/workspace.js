(() => {
 const el = id => document.getElementById(id);
 const list = el('paperList');
 const collection = el('paperlensCollection');
 const titles = ['Attention Is All You Need','BERT','Retrieval-Augmented Generation','LoRA','Chain-of-Thought Prompting'];
 const meta = ['Vaswani et al. · 2017','Devlin et al. · 2018','Lewis et al. · 2020','Hu et al. · 2021','Wei et al. · 2022'];
 const examples = [0,1,3,5,7];
 const art = ['rings','grid','wave','stripes','orbit'];
 function update(){
   const inputs = [...list.querySelectorAll('input')];
   const query = el('filter').value.trim().toLowerCase();
   const selected = inputs.filter(i=>i.checked);
   for(const i of inputs) i.parentElement.hidden = !i.value.toLowerCase().includes(query);
   el('empty').hidden = !inputs.length || inputs.some(i=>!i.parentElement.hidden);
   el('count').textContent = selected.length+' of '+inputs.length;
   el('scope').textContent = selected.length===1?'1 paper selected':selected.length+' papers selected';
   el('suggestions').replaceChildren();
   titles.forEach((name,i)=>{
     if(!selected.some(x=>x.value===name)) return;
     const button = document.createElement('button');
     button.className = 'suggestion';
     const q = sampleQuestions[examples[i]];
     button.innerHTML = '<span class="cover '+art[i]+'" aria-hidden="true"></span><span><b>'+escapeHtml(q)+'</b><small>'+escapeHtml(name)+' · '+meta[i]+'</small></span><span class="arr" aria-hidden="true">→</span>';
     button.onclick = ()=>{questionEl.value=q;updateCharCounter();questionEl.focus()};
     el('suggestions').append(button);
   });
   el('examples').hidden = !el('suggestions').children.length;
 }
 new MutationObserver(()=>{invalidateResult();update()}).observe(list,{childList:true});
 list.addEventListener('change',update);
 el('filter').oninput=update;
 for(const id of ['selectAllPapers','clearPapers']) el(id).addEventListener('click',update);
 el('toggleSources').onclick=()=>{
   const open=el('sourceOptions').classList.toggle('open');
   el('toggleSources').setAttribute('aria-expanded',String(open));
   el('toggleSources').textContent=open?'Hide filters and history':'Show filters and history';
 };
 el('import').onclick=()=>el('importDialog').showModal();
 el('forget').onclick=()=>{
   try { localStorage.removeItem('paperlensRecentQuestions');renderRecentQuestions() }
   catch { el('recentQuestions').textContent='Browser storage is unavailable.' }
 };
 document.querySelectorAll('[data-tab]').forEach(btn=>btn.onclick=()=>{
   const tab=btn.dataset.tab;
   document.querySelectorAll('[data-tab]').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
   document.body.classList.toggle('bench-active', tab==='bench');
   el('bench').hidden=tab!=='bench';
   collection.value=tab==='qasper'?'qasper':'pdf';
   collection.dispatchEvent(new Event('change'));
 });
 update();
})();
