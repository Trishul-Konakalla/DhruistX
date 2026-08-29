import React,{useRef,useState,useEffect,useCallback}from'react';
import{createRoot}from'react-dom/client';
import'./styles.css';
import'./screens.css';
import'./home.css';
import'./status.css';
import'./tips.css';
import'./scan.css';
import logo from'./assets/dhrustix-logo.png';
import{analyzeImage,resolveResultUrl}from'./api.js';

const Icon=({name,size=20})=>{
  const p={
    home:<path d="m3 10 9-7 9 7v10H3Z"/>,
    upload:<><path d="M12 16V4m-5 5 5-5 5 5M5 20h14"/></>,
    report:<><path d="M6 2h9l4 4v16H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2Z"/><path d="M14 2v5h5M8 13h8M8 17h6"/></>,
    shield:<><path d="M12 22s8-3.8 8-10V5l-8-3-8 3v7c0 6.2 8 10 8 10Z"/><path d="m9 12 2 2 4-4"/></>,
    info:<><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></>,
    image:<><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9" r="1.5"/></>,
    arrow:<path d="M5 12h14m-6-6 6 6-6 6"/>,
    check:<path d="m5 12 4 4L19 6"/>,
    download:<><path d="M12 3v12m-5-5 5 5 5-5M5 21h14"/></>,
    alert:<><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><path d="M12 9v4M12 17h.01"/></>,
  };
  return(
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
      {p[name]}
    </svg>
  );
};

const nav=[['home','Home'],['report','Reports'],['shield','Health & Safety'],['info','About Us']];

const CLASS_LABELS={0:'No DR',1:'Mild',2:'Moderate',3:'Severe',4:'Proliferative DR'};
const PROB_KEYS=['no_dr','mild','moderate','severe','proliferative'];
const PROB_LABELS=['No DR','Mild','Moderate','Severe','Proliferative DR'];

const SCAN_STEPS=[
  'Uploading retinal image...',
  'Analyzing retinal image...',
  'Running AI screening...',
  'Generating Grad-CAM explanation...',
  'Analysis complete',
];

function ScanOverlay({preview,stepIndex}){
  return(
    <div className="scan-overlay">
      <div className="scan-modal">
        <div className="scan-image-wrap">
          {preview&&<img src={preview} alt="retinal scan"/>}
          <div className="scan-line"/>
          <div className="scan-pulse"/>
          <div className="scan-ring"/>
        </div>
        <h3>AI Retinal Screening</h3>
        <p>{SCAN_STEPS[Math.min(stepIndex,SCAN_STEPS.length-1)]}</p>
        <div className="scan-steps">
          {SCAN_STEPS.slice(0,4).map((s,i)=>(
            <div key={i} className={
              'scan-step'+(i<stepIndex?' done':i===stepIndex?' active':'')
            }>
              <div className="scan-step-dot"/>
              <span>{s}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function Upload({onAnalyze,analyzing}){
  const ref=useRef();
  const[item,setItem]=useState(null);
  const[drag,setDrag]=useState(false);
  const pick=f=>{
    if(!f?.type?.startsWith('image/'))return;
    const r=new FileReader();
    r.onload=()=>setItem({name:f.name,size:f.size,preview:r.result,file:f});
    r.readAsDataURL(f);
  };

  return(
    <section className="workspace home-upload">
      <div className="dashboard-title">
        <div>
          <p className="eyebrow">SCREENING OVERVIEW</p>
          <h2>Clinical dashboard</h2>
          <p>Monitor retinal screenings and begin a new AI assessment.</p>
        </div>
        <span className="live"><i/>Live system</span>
      </div>

      <div className="intro">
        <div className="intro-icon"><Icon name="upload" size={26}/></div>
        <div>
          <h2>New retinal screening</h2>
          <p>Upload a retinal fundus image to start a new AI assessment.</p>
        </div>
      </div>

      <div className={'dropzone '+(drag?'dragging':'')}
        onClick={()=>!analyzing&&ref.current.click()}
        onDragOver={e=>{e.preventDefault();setDrag(true)}}
        onDragLeave={()=>setDrag(false)}
        onDrop={e=>{e.preventDefault();setDrag(false);pick(e.dataTransfer.files[0])}}>
        <input ref={ref} type="file" accept="image/png,image/jpeg"
          onChange={e=>pick(e.target.files[0])}/>
        {item
          ?<div className="file-state">
            <img src={item.preview} alt={item.name}/>
            <div>
              <b>{item.name}</b>
              <span>{(item.size/1048576).toFixed(1)} MB · Ready for analysis</span>
            </div>
            {!analyzing&&<button onClick={e=>{e.stopPropagation();setItem(null)}}>Remove</button>}
          </div>
          :<>
            <div className="upload-orb"><Icon name="upload" size={35}/></div>
            <h3>Drag and drop your image here</h3>
            <p>or</p>
            <button className="browse" onClick={e=>{e.stopPropagation();ref.current.click()}}>Browse files</button>
            <span className="file-types">Supported: JPG, JPEG, PNG · Maximum 10MB</span>
          </>
        }
      </div>

      <div className="quality-row">
        <div><Icon name="info" size={18}/><b>Tips for best results</b></div>
        <span>• Clear &amp; focused image</span>
        <span>• Proper illumination</span>
        <span>• No blur or dark areas</span>
      </div>

      {item&&(
        <button className="analyze" disabled={analyzing}
          onClick={()=>onAnalyze(item)}
          style={{opacity:analyzing?.5:1,cursor:analyzing?'not-allowed':'pointer'}}>
          <span>{analyzing?'Analyzing...':'Analyze retinal image'}</span>
          {!analyzing&&<Icon name="arrow"/>}
        </button>
      )}

      <p className="privacy">
        <Icon name="shield" size={15}/> Your data is encrypted and handled under clinical privacy standards.
      </p>
    </section>
  );
}

const words={
  hi:{'Home':'होम','History':'इतिहास','Reports':'रिपोर्ट','Health & Safety':'स्वास्थ्य और सुरक्षा','About Us':'हमारे बारे में','Welcome to DhrustiX':'धृष्टिX में आपका स्वागत है','Early detection. Better vision. Healthier lives.':'जल्दी पहचान। बेहतर दृष्टि। स्वस्थ जीवन।','Clinical dashboard':'क्लिनिकल डैशबोर्ड','SCREENING OVERVIEW':'स्क्रीनिंग अवलोकन','New retinal screening':'नई रेटिनल स्क्रीनिंग','How it works':'यह कैसे काम करता है','Upload image':'छवि अपलोड करें','AI analysis':'AI विश्लेषण','Review results':'परिणाम देखें','Your data is safe':'आपका डेटा सुरक्षित है','System operational':'सिस्टम चालू है','All rights reserved.':'सर्वाधिकार सुरक्षित।'},
  te:{'Home':'హోమ్','History':'చరిత్ర','Reports':'నివేదికలు','Health & Safety':'ఆరోగ్యం మరియు భద్రత','About Us':'మా గురించి','Welcome to DhrustiX':'ధృష్టిXకు స్వాగతం','Early detection. Better vision. Healthier lives.':'ముందస్తు గుర్తింపు. మెరుగైన దృష్టి. ఆరోగ్యకరమైన జీవితం.','Clinical dashboard':'క్లినికల్ డ్యాష్బోర్డ్','SCREENING OVERVIEW':'స్క్రీనింగ్ అవలోకనం','New retinal screening':'కొత్త రెటినల్ స్క్రీనింగ్','How it works':'ఇది ఎలా పనిచేస్తుంది','Upload image':'చిత్రాన్ని అప్లోడ్ చేయండి','AI analysis':'AI విశ్లేషణ','Review results':'ఫలితాలను చూడండి','Your data is safe':'మీ డేటా సురక్షితం','System operational':'సిస్టమ్ సిద్ధంగా ఉంది','All rights reserved.':'అన్ని హక్కులు ప్రత్యేకించబడ్డాయి.'}
};

function LanguageSelector(){
  const[lang,setLang]=useState(()=>localStorage.getItem('dhrustix-language')||'en');
  useEffect(()=>{
    localStorage.setItem('dhrustix-language',lang);
    document.documentElement.lang=lang;
    const walk=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
    let n;
    while(n=walk.nextNode()){
      if(n.parentElement?.closest('[data-no-translate]'))continue;
      const source=n.__dhrustiSource??n.nodeValue;
      n.__dhrustiSource=source;
      const key=source.trim();
      const value=lang==='en'?key:words[lang]?.[key];
      if(value)n.nodeValue=source.replace(key,value);
    }
  });
  return(
    <label data-no-translate style={{display:'flex',alignItems:'center',gap:7,fontSize:11,fontWeight:700,color:'#564c77',marginBottom:22}}>
      Language{' '}
      <select value={lang} onChange={e=>setLang(e.target.value)}
        style={{border:'1px solid #d8d3ee',borderRadius:7,padding:'7px 9px',background:'#fff',color:'#5420ad',fontWeight:700}}>
        <option value="en">English</option>
        <option value="hi">हिन्दी</option>
        <option value="te">తెలుగు</option>
      </select>
    </label>
  );
}

function Help(){
  return(
    <aside className="help-panel">
      <LanguageSelector/>
      <h2>How it works</h2>
      <div className="steps">
        {[['1','Upload image','Upload a clear retinal fundus image.'],
          ['2','AI analysis','Our AI assesses image quality and detects findings.'],
          ['3','Review results','Get severity grading and an explainable report.']
        ].map(x=>(
          <div className="step" key={x[0]}>
            <span>{x[0]}</span>
            <div><b>{x[1]}</b><p>{x[2]}</p></div>
          </div>
        ))}
      </div>
      <div className="trust-card">
        <div className="trust-icon"><Icon name="shield" size={24}/></div>
        <div>
          <b>Your data is safe</b>
          <p>Images are securely processed and never shared without consent.</p>
        </div>
      </div>
    </aside>
  );
}

function ProbBars({probs,topClass}){
  return(
    <div className="prob-bars">
      {PROB_KEYS.map((k,i)=>{
        const pct=Math.round((probs[k]||0)*10000)/100;
        const isTop=i===topClass;
        return(
          <div className="prob-row" key={k}>
            <b>{PROB_LABELS[i]}</b>
            <div className="prob-bar-bg">
              <div className={'prob-bar-fill'+(isTop?' top':'')}
                style={{width:`${pct}%`}}/>
            </div>
            <span className="prob-pct">{pct.toFixed(1)}%</span>
          </div>
        );
      })}
    </div>
  );
}

function Screening({record,home}){
  if(!record){
    return(
      <section className="screen-card">
        <Empty text="Upload a retinal image from Home to begin a new assessment." button="Go to Home" click={home}/>
      </section>
    );
  }

  const res=record.result;

  if(!res){
    return(
      <section className="screen-card">
        <div className="screen-head">
          <div>
            <span className="success"><Icon name="check" size={16}/>Image submitted</span>
            <h2>Screening assessment</h2>
            <p>{record.name} · {record.date}</p>
          </div>
          <button className="outline" onClick={home}>New upload</button>
        </div>
        <div className="clinical-note">
          <Icon name="info"/>
          <div>
            <b>Analysis pending</b>
            <p>This record was saved before AI analysis completed. Upload the image again to run a full screening.</p>
          </div>
        </div>
      </section>
    );
  }

  const{prediction,probabilities,gradcam,timing}=res;
  const confPct=Math.round(prediction.confidence*10000)/100;
  const isReferable=prediction.class_id>=2;
  const badgeClass=prediction.class_id===0?'no-dr':prediction.class_id===1?'mild':'referable';

  const handleDownload=()=>{
    const lines=[
      'DhrustiX AI Screening Report',
      '==============================',
      `Image     : ${record.name}`,
      `Date      : ${record.date}`,
      `Record ID : ${record.id}`,
      '',
      'AI RESULT',
      '---------',
      `Predicted Class : ${prediction.label}`,
      `Confidence      : ${confPct}%`,
      '',
      'CLASS PROBABILITIES',
      '-------------------',
      ...PROB_KEYS.map((k,i)=>`${PROB_LABELS[i].padEnd(18)}: ${(Math.round((probabilities[k]||0)*10000)/100).toFixed(2)}%`),
      '',
      'TIMING',
      '------',
      `Preprocessing : ${timing?.preprocessing_s??'—'}s`,
      `Inference     : ${timing?.inference_s??'—'}s`,
      `Grad-CAM      : ${timing?.gradcam_s??'—'}s`,
      `Total         : ${timing?.total_s??'—'}s`,
      '',
      'DISCLAIMER',
      '----------',
      'AI-assisted screening result. Clinical confirmation by a qualified',
      'ophthalmologist is recommended before any medical decision.',
      'Grad-CAM highlights regions that contributed most strongly to the',
      "model's prediction. It does not confirm clinical DR lesions.",
    ];
    const blob=new Blob([lines.join('\n')],{type:'text/plain'});
    const a=document.createElement('a');
    a.href=URL.createObjectURL(blob);
    a.download=`DhrustiX_Report_${record.id}.txt`;
    a.click();
  };

  return(
    <section className="screen-card">
      <div className="screen-head">
        <div>
          <span className="success"><Icon name="check" size={16}/>Analysis complete</span>
          <h2>Screening assessment</h2>
          <p>{record.name} · {record.date}</p>
        </div>
        <button className="outline" onClick={home}>New upload</button>
      </div>

      <div className="result-grid">
        <div className="image-review">
          <img src={record.preview} alt="Fundus image"/>
          <span>Fundus image reviewed</span>
        </div>
        <div className="finding">
          <p>AI severity grade</p>
          <h3>{prediction.label}</h3>
          <span className={`result-badge ${badgeClass}`}>
            {isReferable?'Referable DR detected':'No referral needed'}
          </span>
          <div className="confidence">
            <b>{confPct}%</b>
            <span>Model confidence</span>
          </div>
          <ProbBars probs={probabilities} topClass={prediction.class_id}/>
        </div>
      </div>

      {gradcam&&(
        <div className="gradcam-section">
          <h4>AI Explanation — Grad-CAM</h4>
          <p>
            Grad-CAM highlights the image regions that contributed most strongly to the model's prediction.
            This is an explainability visualization, not a clinical lesion map.
          </p>
          <div className="gradcam-grid">
            <div className="gradcam-img-wrap">
              <img src={record.preview} alt="Original fundus"/>
              <span>Original image</span>
            </div>
            <div className="gradcam-img-wrap">
              <img src={resolveResultUrl(gradcam.overlay_url)} alt="Grad-CAM overlay"
                onError={e=>{e.target.style.display='none'}}/>
              <span>Grad-CAM overlay</span>
            </div>
          </div>
        </div>
      )}

      <div className="clinical-note">
        <Icon name="info"/>
        <div>
          <b>Clinical review recommended</b>
          <p>AI-assisted screening result. Confirmation by a qualified ophthalmologist is recommended before any clinical decision. This is not a final diagnosis.</p>
        </div>
      </div>

      <button className="analyze" onClick={handleDownload}>
        <Icon name="download"/>
        <span>Download screening report</span>
      </button>
    </section>
  );
}

function Empty({text,button,click}){
  return(
    <div className="empty">
      <Icon name="upload" size={32}/>
      <h2>Nothing to show yet</h2>
      <p>{text}</p>
      {button&&<button className="browse" onClick={click}>{button}</button>}
    </div>
  );
}

function History({data,open}){
  return(
    <section className="list-card">
      <div className="section-heading">
        <div>
          <h2>Screening history</h2>
          <p>All submitted retinal images appear here.</p>
        </div>
        <span className="count">{data.length} total</span>
      </div>
      {data.length
        ?<div className="history-list">
          {data.map(x=>(
            <div className="history-row" key={x.id} onClick={()=>open(x)}>
              <img src={x.preview} alt={x.name}/>
              <div>
                <b>{x.name}</b>
                <span>{x.date} · ID {x.id}</span>
              </div>
              <em>{x.result?x.result.prediction.label:'Pending'}</em>
              <span className={x.result?'completed':'pending'}>
                {x.result
                  ?`${Math.round(x.result.prediction.confidence*10000)/100}% conf`
                  :'Awaiting analysis'}
              </span>
            </div>
          ))}
        </div>
        :<Empty text="Your submitted uploads and results will appear here."/>
      }
    </section>
  );
}

function Info({about}){
  return(
    <section className="info-page">
      {about
        ?<>
          <img src={logo} alt="DhrustiX"/>
          <div>
            <p className="eyebrow">SMART INDIA HACKATHON 2026</p>
            <h2>Vision beyond limits.</h2>
          </div>
          <p className="lead">DhrustiX is an explainable AI platform for early diabetic retinopathy screening in rural and underserved communities.</p>
          <Cards items={[
            ['Our theme','MedTech / BioTech / HealthTech — making high-quality retinal screening accessible where specialist care is limited.'],
            ['What we implement','Image quality assessment, DR severity grading, Grad-CAM explainability, confidence scores and clinician-ready reports.'],
            ['What happens next','Health workers upload images; DhrustiX prioritises referable cases for ophthalmologist review and follow-up.'],
          ]}/>
          <div className="mission">
            <b>Our mission</b>
            <span>Prevent avoidable vision loss through accessible, trustworthy and clinically meaningful AI.</span>
          </div>
        </>
        :<>
          <span className="page-icon"><Icon name="shield" size={32}/></span>
          <div>
            <h2>Health &amp; Safety</h2>
            <p className="lead">DhrustiX supports early screening; it does not replace professional clinical judgment.</p>
          </div>
          <Cards items={[
            ['For patients','Use a trained operator and approved fundus camera. Do not delay urgent eye care because of an app result.'],
            ['For clinicians','Review AI findings alongside patient history and retinal examination before making clinical decisions.'],
            ['Data protection','Images are encrypted in transit and handled only for screening and authorised clinical review.'],
          ]}/>
        </>
      }
    </section>
  );
}

function Cards({items}){
  return(
    <div className="info-columns">
      {items.map(x=>(
        <article key={x[0]}>
          <h3>{x[0]}</h3>
          <p>{x[1]}</p>
        </article>
      ))}
    </div>
  );
}

function App(){
  const[page,setPage]=useState('Home');
  const[current,setCurrent]=useState(null);
  const[history,setHistory]=useState([]);
  const[analyzing,setAnalyzing]=useState(false);
  const[scanStep,setScanStep]=useState(0);
  const[scanPreview,setScanPreview]=useState(null);
  const[error,setError]=useState(null);

  const analyze=useCallback(async(item)=>{
    setError(null);
    setAnalyzing(true);
    setScanPreview(item.preview);
    setScanStep(0);

    const stepTimer=setInterval(()=>{
      setScanStep(s=>Math.min(s+1,3));
    },900);

    try{
      const data=await analyzeImage(item.file);
      clearInterval(stepTimer);
      setScanStep(4);

      await new Promise(r=>setTimeout(r,600));

      const record={
        ...item,
        id:'DX'+Date.now().toString().slice(-6),
        date:new Date().toLocaleDateString('en-IN',{day:'2-digit',month:'short',year:'numeric'}),
        result:data,
      };
      setCurrent(record);
      setHistory(h=>[record,...h]);
      setPage('Home');
    }catch(e){
      clearInterval(stepTimer);
      setError(e.message||'Analysis failed. Please try again.');
    }finally{
      setAnalyzing(false);
      setScanStep(0);
      setScanPreview(null);
    }
  },[]);

  const goHome=()=>{setCurrent(null);setPage('Home');};

  let content;
  if(page==='Home'){
    content=current
      ?<Screening record={current} home={goHome}/>
      :<div className="content-grid">
        <div>
          <Upload onAnalyze={analyze} analyzing={analyzing}/>
          {error&&(
            <div className="error-banner">
              <Icon name="alert" size={16}/>
              <div>
                <b>Analysis failed</b>
                <p style={{margin:'4px 0 0',fontSize:11}}>{error}</p>
              </div>
            </div>
          )}
        </div>
        <Help/>
      </div>;
  }else if(page==='Reports'){
    content=<History data={history} open={x=>{setCurrent(x);setPage('Home')}}/>;
  }else{
    content=<Info about={page==='About Us'}/>;
  }

  return(
    <div className="app-shell">
      {analyzing&&<ScanOverlay preview={scanPreview} stepIndex={scanStep}/>}
      <aside className="sidebar">
        <div className="brand">
          <img src={logo} alt="DhrustiX"/>
          <div>
            <strong>Dhrusti<span>X</span></strong>
            <small>Smart Eye-care Platform</small>
          </div>
        </div>
        <nav>
          {nav.map(([i,n])=>(
            <button className={page===n?'nav-item active':'nav-item'}
              onClick={()=>{setPage(n);if(n==='Home')setCurrent(null);}}
              key={n}>
              <Icon name={i}/><span>{n}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-note">
          <div className="note-title">
            <Icon name="shield" size={17}/><b>AI-assisted screening</b>
          </div>
          <p>This tool supports clinical decisions. Consult an ophthalmologist for diagnosis.</p>
        </div>
        <div className="sidebar-bottom">
          <span className="status-dot"/>System operational
        </div>
      </aside>
      <main className="main-content">
        <header>
          <div>
            <p className="eyebrow">AI-POWERED RETINAL SCREENING</p>
            <h1>{page==='Home'?'Welcome to DhrustiX':page}</h1>
            <p className="subtitle">Early detection. Better vision. Healthier lives.</p>
          </div>
        </header>
        {content}
        <footer>
          <span>© 2026 DhrustiX. All rights reserved.</span>
          <div><a>Privacy Policy</a><a>Terms of Service</a><a>Contact Us</a></div>
        </footer>
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App/>);
