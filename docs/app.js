(() => {
  "use strict";
  const data = window.RESEARCH_DATA;
  const $ = id => document.getElementById(id);
  if (!data || !Array.isArray(data.frontiers) || !Array.isArray(data.countries)) {
    const error = document.createElement("div");
    error.className = "data-error page-width";
    error.textContent = "The research data could not be loaded. Keep the data folder beside this page, or download the complete demo from the repository.";
    $("main").prepend(error);
    return;
  }

  const COLORS = {1:"#4167a1",3:"#08796f",6:"#b67b1d",9:"#8b5a90"};
  const RECOVERY_COLORS = {0:"#08796f",0.5:"#4167a1",1:"#b67b1d"};
  const PATTERNS = {aligned:"Aligned returns",permuted:"Permuted returns",opposed:"Opposed returns"};
  const RECOVERY_LABELS = {0:"Minimum grant",0.5:"Intermediate contract",1:"Public-service priority"};
  const FUNDING = [0,.1,.25,.5,.75,.9,1];
  const FOCUS = new Set(["FR","DE","BE"]);
  const state = {alignment:"opposed",capacity:3,fundingIndex:3,epsilon:.05,recovery:.5,focusOnly:false};
  const format = (v, places=3) => Number(v).toLocaleString("en-GB", {minimumFractionDigits:places,maximumFractionDigits:places});
  const formatPremium = v => v !== 0 && Math.abs(v) < .001 ? Number(v).toPrecision(3) : format(v);
  const pct = (v,places=1) => `${format(v*100,places)}%`;
  const escape = value => String(value).replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[char]));
  const same = (a,b) => Math.abs(Number(a)-Number(b))<1e-10;
  const svgEl = (tag, attrs={}, content="") => `<${tag} ${Object.entries(attrs).map(([k,v])=>`${k}="${escape(v)}"`).join(" ")}>${content}</${tag}>`;

  function chartFrame(container, options) {
    const width = Math.max(280, Math.floor(container.getBoundingClientRect().width));
    const height = width < 500 ? 294 : 330;
    const margin = {left:52,right:20,top:25,bottom:56};
    const plotWidth=width-margin.left-margin.right, plotHeight=height-margin.top-margin.bottom;
    const x = value => margin.left+(value-options.xmin)/(options.xmax-options.xmin)*plotWidth;
    const y = value => margin.top+plotHeight-(value-options.ymin)/(options.ymax-options.ymin)*plotHeight;
    let markup = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="${options.id}-title ${options.id}-desc"><title id="${options.id}-title">${escape(options.title)}</title><desc id="${options.id}-desc">${escape(options.description)}</desc>`;
    const yTicks=options.yticks||5;
    for(let i=0;i<yTicks;i++) {
      const value=options.ymin+(options.ymax-options.ymin)*i/(yTicks-1), yy=y(value);
      markup+=svgEl("line",{x1:margin.left,y1:yy,x2:width-margin.right,y2:yy,stroke:"#e5ecef","stroke-width":1});
      markup+=svgEl("text",{x:margin.left-10,y:yy+4,"text-anchor":"end"},format(value,2));
    }
    const xTicks=options.xticks || (width<500 ? 4:5);
    for(let i=0;i<xTicks;i++) {
      const value=options.xmin+(options.xmax-options.xmin)*i/(xTicks-1), xx=x(value);
      markup+=svgEl("line",{x1:xx,y1:margin.top,x2:xx,y2:height-margin.bottom,stroke:"#f0f4f6","stroke-width":1});
      markup+=svgEl("text",{x:xx,y:height-margin.bottom+23,"text-anchor":"middle"},options.integerX?String(Math.round(value)):format(value,1));
    }
    markup+=svgEl("text",{class:"axis-title",x:margin.left,y:12},escape(options.yLabel));
    markup+=svgEl("text",{class:"axis-title",x:margin.left+plotWidth/2,y:height-9,"text-anchor":"middle"},escape(options.xLabel));
    return {markup,width,height,margin,x,y};
  }

  function plotSeries(points, x, y, color, selected, dashed=false) {
    const path=points.map((p,i)=>`${i?"L":"M"}${x(p.x).toFixed(2)},${y(p.y).toFixed(2)}`).join(" ");
    let markup=svgEl("path",{d:path,fill:"none",stroke:color,"stroke-width":selected?2.8:1.6,"stroke-linejoin":"round","stroke-linecap":"round",opacity:selected?1:.54,...(dashed?{"stroke-dasharray":"5 4"}:{})});
    for(const point of points)markup+=svgEl("circle",{cx:x(point.x),cy:y(point.y),r:selected?3.5:2.7,fill:color,opacity:selected?1:.7},svgEl("title",{},escape(point.label||`${format(point.x)}; ${format(point.y)}`)));
    return markup;
  }

  function renderFrontier() {
    const rows=data.frontiers.filter(r=>r.alignment===state.alignment);
    const chosen=rows.find(r=>Number(r.K)===state.capacity&&same(r.theta,FUNDING[state.fundingIndex]));
    if(!chosen)return;
    const descriptions={
      opposed:"Higher private returns are assigned to projects with lower exposure weights.",
      permuted:"Private returns are reassigned across the exposure-weight ranking.",
      aligned:"Private returns increase with exposure weights. Review success also affects priority."
    };
    $("alignment-explanation").textContent=descriptions[state.alignment];
    $("funding-value").textContent=format(FUNDING[state.fundingIndex],2);
    $("funding").setAttribute("aria-valuetext",`${format(FUNDING[state.fundingIndex],2)}; public budget ${format(chosen.budget)}; qualified service ${format(chosen.public_qualified_service)}`);
    $("frontier-subtitle").textContent=`${PATTERNS[state.alignment]} · 27 projects`;
    $("capacity-cost").textContent=format(chosen.prepaid_capacity_cost);
    $("metric-budget").textContent=format(chosen.budget);
    $("metric-service").textContent=format(chosen.public_qualified_service,4);
    $("metric-grants").textContent=format(chosen.grant_expenditure);
    $("metric-private").textContent=format(chosen.private_contributions);
    const premium=Number(chosen.grant_social_priority)-Number(chosen.grant_minimum);
    const position=FUNDING[state.fundingIndex];
    let insight;
    if(premium===0)insight="Here the minimum-grant contract also attains public-service priority. The funding positions therefore coincide. Return alignment is measured before review-success adjustments.";
    else {
      insight=`At ${state.capacity} review slots, public-service priority requires ${formatPremium(premium)} more in capital grants than the minimum-grant contract. `;
      insight+=position===0?"This selection uses the minimum grant needed to finance all 27 projects.":position===1?"This selection supplies the grant needed to preserve public-service priority.":"The selected contract uses part of that financing range to increase qualified service.";
    }
    $("frontier-insight").textContent=insight;
    let xmin=Math.min(...rows.map(r=>Number(r.budget))),xmax=Math.max(...rows.map(r=>Number(r.budget)));
    const padding=Math.max(.08,(xmax-xmin)*.055);xmin=Math.floor((xmin-padding)*10)/10;xmax=Math.ceil((xmax+padding)*10)/10;
    const ymin=Math.floor((Math.min(...rows.map(r=>Number(r.public_qualified_service)))-.012)*20)/20;
    const ymax=Math.min(1,Math.ceil((Math.max(...rows.map(r=>Number(r.public_qualified_service)))+.008)*20)/20);
    const chart=chartFrame($("frontier-chart"),{id:"frontier-svg",title:"Public budget and qualified service",description:`${PATTERNS[state.alignment]}. Selected ${state.capacity} reviews, public budget ${format(chosen.budget)}, qualified service ${format(chosen.public_qualified_service,4)}.`,xmin,xmax,ymin,ymax,xLabel:"Public budget · model units",yLabel:"Qualified service"});
    let markup=chart.markup;
    const capacities=[1,3,6,9].sort((a,b)=>(a===state.capacity)-(b===state.capacity));
    for(const k of capacities){
      const points=rows.filter(r=>Number(r.K)===k).sort((a,b)=>a.theta-b.theta).map(r=>({x:Number(r.budget),y:Number(r.public_qualified_service),label:`${k} slots; funding position ${r.theta}; budget ${format(r.budget)}; service ${format(r.public_qualified_service,4)}`}));
      markup+=plotSeries(points,chart.x,chart.y,COLORS[k],k===state.capacity,k===6||k===9);
    }
    const cx=chart.x(Number(chosen.budget)),cy=chart.y(Number(chosen.public_qualified_service));
    markup+=svgEl("circle",{cx,cy,r:8,fill:"white",stroke:COLORS[state.capacity],"stroke-width":2.5});
    markup+=svgEl("circle",{cx,cy,r:3.5,fill:COLORS[state.capacity]});
    const labelWidth=115,lx=Math.max(chart.margin.left+2,Math.min(cx-labelWidth/2,chart.width-chart.margin.right-labelWidth)),ly=cy>chart.margin.top+39?cy-38:cy+16;
    markup+=svgEl("rect",{x:lx,y:ly,width:labelWidth,height:25,rx:5,fill:"#fff",stroke:"#dce5e9"});
    markup+=svgEl("text",{class:"selection-label",x:lx+labelWidth/2,y:ly+17,"text-anchor":"middle"},`${state.capacity} slots · ${format(chosen.public_qualified_service,3)}`);
    markup+="</svg>";$("frontier-chart").innerHTML=markup;
    $("frontier-chart").setAttribute("aria-label",`${PATTERNS[state.alignment]}; selected ${state.capacity} slots, budget ${format(chosen.budget)}, service ${format(chosen.public_qualified_service,4)}`);
    $("frontier-legend").innerHTML=[1,3,6,9].map(k=>`<span class="legend-item ${k===state.capacity?"current":""}"><span class="legend-line" style="background:${COLORS[k]}"></span>${k} review ${k===1?"slot":"slots"}</span>`).join("");
  }

  function renderCommitment() {
    const e=state.epsilon,p=.5-2*e,g1=.25+2*e,g2=.75-2*e,q1=.75-e,q2=.75+e,w=2.25-e;
    $("surplus-value").textContent=format(e,2);
    $("surplus").setAttribute("aria-valuetext",`${format(e,2)} surplus for each project; committed service ${format(w,2)}`);
    $("committed-service").textContent=format(w,2);
    $("committed-bar").style.width=`${100*w/2.5}%`;
    $("grant-one").textContent=format(g1,2);$("grant-two").textContent=format(g2,2);
    $("private-one").textContent=format(1-g1,2);$("private-two").textContent=format(3-g2,2);
    $("priority-one").textContent=pct(p,0);$("priority-two").textContent=pct(1-p,0);
    $("qualified-one").textContent=pct(q1,0);$("qualified-two").textContent=pct(q2,0);
  }

  function renderRecovery() {
    const selected=data.recovery.filter(r=>same(r.theta,state.recovery)).sort((a,b)=>a.period-b.period);
    if(!selected.length)return;
    $("recovery-budget").textContent=format(selected[0].budget,3);
    $("recovery-first").textContent=format(selected[0].qualified_service,4);
    $("recovery-last").textContent=format(selected[selected.length-1].qualified_service,4);
    const chart=chartFrame($("recovery-chart"),{id:"recovery-svg",title:"Qualified service during recovery",description:`Nine model periods and three review slots. Highlighted ${RECOVERY_LABELS[state.recovery]}, budget ${format(selected[0].budget)}.`,xmin:1,xmax:9,ymin:.75,ymax:1,xticks:5,integerX:true,yticks:6,xLabel:"Recovery period",yLabel:"Qualified service"});
    let markup=chart.markup;
    const contracts=[0,.5,1].sort((a,b)=>(a===state.recovery)-(b===state.recovery));
    for(const theta of contracts){
      const points=data.recovery.filter(r=>same(r.theta,theta)).sort((a,b)=>a.period-b.period).map(r=>({x:Number(r.period),y:Number(r.qualified_service),label:`${RECOVERY_LABELS[theta]}; period ${r.period}; service ${format(r.qualified_service,4)}`}));
      markup+=plotSeries(points,chart.x,chart.y,RECOVERY_COLORS[theta],theta===state.recovery,theta===.5||theta===1);
    }
    markup+="</svg>";$("recovery-chart").innerHTML=markup;
    $("recovery-chart").setAttribute("aria-label",`Service over nine recovery periods. Highlighted ${RECOVERY_LABELS[state.recovery]} with budget ${format(selected[0].budget)}.`);
    $("recovery-legend").innerHTML=[0,.5,1].map(t=>`<span class="legend-item ${t===state.recovery?"current":""}"><span class="legend-line" style="background:${RECOVERY_COLORS[t]}"></span>${RECOVERY_LABELS[t]}</span>`).join("");
  }

  function renderCountryHighlights() {
    $("country-highlights").innerHTML=["FR","DE","BE"].map(code=>{
      const c=data.countries.find(r=>r.country_code===code);if(!c)return "";
      return `<article class="country-highlight"><div><h3>${escape(c.country)}</h3><p>${format(Number(c.service_weight)*100,2)}% of total service weight</p></div><div class="country-adoption"><strong>${format(c.adoption_2024_percent,2)}%</strong><span>AI adoption</span></div></article>`;
    }).join("");
  }

  function renderCountries() {
    const localName = name => window.labCountryName?.(name) ?? name;
    const term=$("country-search").value.trim().toLocaleLowerCase(),sort=$("country-sort").value;
    const rows=data.countries.filter(c=>(!state.focusOnly||FOCUS.has(c.country_code))&&(!term||localName(c.country).toLocaleLowerCase().includes(term)||c.country.toLocaleLowerCase().includes(term)||c.country_code.toLowerCase().includes(term))).sort((a,b)=>sort==="name"?localName(a.country).localeCompare(localName(b.country),document.documentElement.lang):Number(b.adoption_2024_percent)-Number(a.adoption_2024_percent));
    const maxRate=Math.max(...data.countries.map(c=>Number(c.adoption_2024_percent)));
    $("country-rows").innerHTML=rows.map(c=>`<tr class="${FOCUS.has(c.country_code)?"focus-country":""}"><td class="country-name-cell"><span class="country-code">${escape(c.country_code)}</span>${escape(c.country)}</td><td class="rate-cell"><div class="country-rate"><div class="country-bar-track" aria-hidden="true"><div class="country-bar-fill" style="width:${100*Number(c.adoption_2024_percent)/maxRate}%"></div></div><span>${format(c.adoption_2024_percent,2)}%</span></div></td><td class="weight-cell">${format(Number(c.service_weight)*100,2)}%</td></tr>`).join("");
    $("country-count").textContent=`${rows.length} ${rows.length===1?"country":"countries"}${state.focusOnly?" · France, Germany and Belgium":" · EU27"}${term?" · filtered":""}`;
    $("country-empty").hidden=rows.length>0;
    $("all-countries").classList.toggle("selected",!state.focusOnly);$("all-countries").setAttribute("aria-pressed",String(!state.focusOnly));
    $("focus-countries").classList.toggle("selected",state.focusOnly);$("focus-countries").setAttribute("aria-pressed",String(state.focusOnly));
  }

  $("alignment").addEventListener("change",e=>{state.alignment=e.target.value;renderFrontier();});
  $("capacity").addEventListener("change",e=>{state.capacity=Number(e.target.value);renderFrontier();});
  $("funding").addEventListener("input",e=>{state.fundingIndex=Number(e.target.value);renderFrontier();});
  $("surplus").addEventListener("input",e=>{state.epsilon=Number(e.target.value)/100;renderCommitment();});
  $("recovery-contract").addEventListener("change",e=>{state.recovery=Number(e.target.value);renderRecovery();});
  $("country-search").addEventListener("input",renderCountries);
  $("country-sort").addEventListener("change",renderCountries);
  $("all-countries").addEventListener("click",()=>{state.focusOnly=false;renderCountries();});
  $("focus-countries").addEventListener("click",()=>{state.focusOnly=true;$("country-search").value="";renderCountries();});

  renderFrontier();renderCommitment();renderRecovery();renderCountryHighlights();renderCountries();
  let resizeFrame=0;
  const redraw=()=>{cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(()=>{renderFrontier();renderRecovery();});};
  window.addEventListener("resize",redraw,{passive:true});
  if("ResizeObserver"in window){
    let lastWidth=0;
    const observer=new ResizeObserver(entries=>{const width=entries[0].contentRect.width;if(Math.abs(width-lastWidth)>1){lastWidth=width;redraw();}});
    observer.observe($("frontier-chart"));
  }
  const navLinks=[...document.querySelectorAll(".section-nav a")];
  const navSections=["frontier","commitment","recovery","exposure"].map($);
  const sectionNav=document.querySelector(".section-nav");
  function updateActiveNav(){
    const anchorOffset=parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop)||0;
    const threshold=Math.max(sectionNav.getBoundingClientRect().height+12,anchorOffset+2);
    let active="frontier";
    for(const section of navSections){
      if(section.getBoundingClientRect().top<=threshold)active=section.id;
      else break;
    }
    navLinks.forEach(link=>{
      const current=link.hash===`#${active}`;
      link.classList.toggle("active",current);
      if(current)link.setAttribute("aria-current","location");
      else link.removeAttribute("aria-current");
    });
  }
  let navFrame=0;
  const scheduleNavUpdate=()=>{
    if(navFrame)return;
    navFrame=requestAnimationFrame(()=>{navFrame=0;updateActiveNav();});
  };
  window.addEventListener("scroll",scheduleNavUpdate,{passive:true});
  window.addEventListener("resize",scheduleNavUpdate,{passive:true});
  window.addEventListener("hashchange",scheduleNavUpdate);
  window.addEventListener("pageshow",scheduleNavUpdate);
  if(document.fonts)document.fonts.ready.then(scheduleNavUpdate);
  updateActiveNav();
})();
