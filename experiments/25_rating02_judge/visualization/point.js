// Called by the existing player's point-selection handler.
function comparisonPanel(ep, event) {
  const el = window.HE.ui.el;
  const data = comparisons.events[event.key];
  const symbols = ['●','■','▲','◆','✚'];
  const color = i => i < 3 ? 'human' : 'llm';
  const legend = comparisons.names.map((name,i) => el('span',{class:'judge-label'},[
    el('b',{class:color(i),text:symbols[i]}), ' '+name
  ]));
  const panel = el('section',{class:'comparison'},[
    el('h2',{text:ep.id+'　'+event.target+'　step '+event.step}),
    el('h3',{text:'意図翻訳文'}), el('p',{class:'quoted intent',text:event.output.intent}),
    el('h3',{text:'採点結果'}),el('div',{class:'judge-legend'},legend)
  ]);
  for (const cid of event.criteria) {
    const values = data[cid];
    const row = el('div',{class:'score-row'});
    const card = comparisons.criteria[cid];
    row.append(el('div',{class:'criterion-name',text:card}));
    const scale = el('div',{class:'scale'});
    const buckets=['1','2','3','4','5','cannot_judge','not_applicable'];
    const axisLabels=['1','2','3','4','5','判定不可','対象外'];
    buckets.forEach((score,k)=>{
      const members = comparisons.names.map((_,i)=>i).filter(i=>values[i]===score);
      const group = el('div',{class:'markers'});
      for (const i of members) {
        const title=comparisons.names[i]+'　'+axisLabels[k];
        group.append(el('span',{class:color(i),title,'aria-label':title,text:symbols[i]}));
      }
      scale.append(el('div',{class:'tick'+(k>=5?' special':'')},[el('span',{class:'tick-label',text:axisLabels[k]}),group]));
    });
    row.append(scale);panel.append(row);
  }
  return panel;
}
