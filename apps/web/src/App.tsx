import {useEffect,useRef,useState} from 'react';
import {FilesetResolver,HandLandmarker,PoseLandmarker} from '@mediapipe/tasks-vision';
import type {FrameFeatures,Point,ServerMessage} from './types';

const API=import.meta.env.VITE_API_URL||'http://localhost:8000';
const WS=import.meta.env.VITE_WS_URL||'ws://localhost:8000';
const WASM=import.meta.env.VITE_MEDIAPIPE_WASM_PATH||'/mediapipe/wasm';
const HAND=import.meta.env.VITE_HAND_MODEL_PATH||'/models/hand_landmarker.task';
const POSE=import.meta.env.VITE_POSE_MODEL_PATH||'/models/pose_landmarker_lite.task';
const SUGGESTED_LABELS=['سلام','ممنون','بله','خیر','کمک'];

type SampleStats={total:number;by_label:Record<string,number>;by_signer:Record<string,number>;target_per_label:number};
const EMPTY_STATS:SampleStats={total:0,by_label:{},by_signer:{},target_per_label:15};
const points=(xs?:Array<{x:number;y:number;z:number;visibility?:number}>):Point[]=> (xs||[]).map(p=>({...p,visibility:p.visibility??1}));

export default function App(){
  const video=useRef<HTMLVideoElement>(null);
  const canvas=useRef<HTMLCanvasElement>(null);
  const stream=useRef<MediaStream|null>(null);
  const hand=useRef<HandLandmarker|null>(null);
  const pose=useRef<PoseLandmarker|null>(null);
  const socket=useRef<WebSocket|null>(null);
  const raf=useRef(0);
  const last=useRef(-1);
  const sent=useRef(0);
  const frames=useRef<FrameFeatures[]>([]);
  const record=useRef(false);
  const soundRef=useRef(false);

  const [on,setOn]=useState(false);
  const [busy,setBusy]=useState(false);
  const [status,setStatus]=useState('برای شروع دوربین را فعال کنید.');
  const [model,setModel]=useState(false);
  const [fps,setFps]=useState(0);
  const [hands,setHands]=useState(0);
  const [prediction,setPrediction]=useState('دست را مقابل دوربین قرار دهید');
  const [confidence,setConfidence]=useState(0);
  const [topPredictions,setTopPredictions]=useState<Array<{label:string;confidence:number}>>([]);
  const [captions,setCaptions]=useState<string[]>([]);
  const [label,setLabel]=useState('سلام');
  const [signerId,setSignerId]=useState('signer_01');
  const [consent,setConsent]=useState(false);
  const [recording,setRecording]=useState(false);
  const [sampleStatus,setSampleStatus]=useState('');
  const [sound,setSound]=useState(false);
  const [stats,setStats]=useState<SampleStats>(EMPTY_STATS);

  soundRef.current=sound;

  const refreshStats=async()=>{
    try{
      const response=await fetch(API+'/api/v1/samples/stats');
      if(response.ok)setStats(await response.json());
    }catch{
      setSampleStatus('برای دریافت آمار نمونه‌ها، اتصال سرور را بررسی کنید.');
    }
  };

  const stop=()=>{
    record.current=false;
    setRecording(false);
    cancelAnimationFrame(raf.current);
    socket.current?.close();
    stream.current?.getTracks().forEach(t=>t.stop());
    hand.current?.close();
    pose.current?.close();
    socket.current=null;
    stream.current=null;
    hand.current=null;
    pose.current=null;
    if(video.current)video.current.srcObject=null;
    setOn(false);
    setModel(false);
    setStatus('دوربین خاموش شد.');
  };

  useEffect(()=>{
    refreshStats();
    return ()=>stop();
  },[]);

  const speak=(text:string)=>{
    if(!('speechSynthesis'in window)){
      setStatus('گفتار در این مرورگر پشتیبانی نمی‌شود.');
      return;
    }
    window.speechSynthesis.cancel();
    const utterance=new SpeechSynthesisUtterance(text);
    utterance.lang='fa-IR';
    utterance.rate=.9;
    window.speechSynthesis.speak(utterance);
  };

  const start=async()=>{
    setBusy(true);
    try{
      const camera=await navigator.mediaDevices.getUserMedia({
        video:{width:1280,height:720,facingMode:'user'},
        audio:false
      });
      stream.current=camera;
      if(!video.current)throw Error('video element missing');
      video.current.srcObject=camera;
      await video.current.play();
      const files=await FilesetResolver.forVisionTasks(WASM);
      hand.current=await HandLandmarker.createFromOptions(files,{
        baseOptions:{modelAssetPath:HAND,delegate:'GPU'},
        runningMode:'VIDEO',
        numHands:2
      });
      pose.current=await PoseLandmarker.createFromOptions(files,{
        baseOptions:{modelAssetPath:POSE,delegate:'GPU'},
        runningMode:'VIDEO',
        numPoses:1
      });
      setOn(true);

      const ws=new WebSocket(WS+'/api/v1/sessions/'+crypto.randomUUID()+'/stream');
      socket.current=ws;
      ws.onmessage=event=>{
        const message=JSON.parse(event.data) as ServerMessage;
        if(message.type==='ready')setModel(!!message.model_loaded);
        if(message.type==='info')setStatus(message.message||'');
        if(message.type==='prediction'){
          setTopPredictions(message.topk||[]);
          const label=message.label||'';
          const isPrompt=label==='دست را مقابل دوربین قرار دهید';
          const accepted=message.accepted??((message.confidence||0)>=0.85);
          setPrediction(isPrompt?label:(accepted?label:'علامت نامطمئن'));
          setConfidence(message.confidence||0);
        }
        if(message.type==='final'&&message.text){
          setCaptions(old=>old[old.length-1]===message.text?old:[...old,message.text!].slice(-8));
          if(soundRef.current)speak(message.text);
        }
      };
      ws.onopen=()=>setStatus('اتصال زنده برقرار شد.');
      ws.onerror=()=>setStatus('سرور متصل نیست؛ FastAPI را اجرا کنید.');

      let count=0;
      let lastFps=performance.now();
      const loop=()=>{
        const currentVideo=video.current;
        const handDetector=hand.current;
        const poseDetector=pose.current;
        if(!currentVideo||!handDetector||!poseDetector)return;

        if(currentVideo.readyState>=2&&currentVideo.currentTime!==last.current){
          last.current=currentVideo.currentTime;
          const now=performance.now();
          const handResult=handDetector.detectForVideo(currentVideo,now);
          const poseResult=poseDetector.detectForVideo(currentVideo,now);
          let left:Point[]=[];
          let right:Point[]=[];

          (handResult.landmarks||[]).forEach((landmarks,index)=>{
            const side=handResult.handedness?.[index]?.[0]?.categoryName?.toLowerCase()||'';
            // MediaPipe handedness assumes mirrored input. The video passed to
            // detectForVideo is the raw, unmirrored camera frame; CSS mirrors
            // only the preview, so swap the reported side to match OpenPose.
            if(side.includes('left'))right=points(landmarks);
            else if(side.includes('right'))left=points(landmarks);
          });

          const frame:FrameFeatures={
            timestamp:Date.now(),
            left_hand:left,
            right_hand:right,
            pose:points(poseResult.landmarks?.[0])
          };
          setHands((left.length?1:0)+(right.length?1:0));

          if(canvas.current){
            const layer=canvas.current;
            const context=layer.getContext('2d');
            if(context){
              layer.width=currentVideo.videoWidth;
              layer.height=currentVideo.videoHeight;
              context.clearRect(0,0,layer.width,layer.height);
              context.fillStyle='#4ce0bd';
              [...left,...right].forEach(point=>{
                context.beginPath();
                context.arc(point.x*layer.width,point.y*layer.height,4,0,Math.PI*2);
                context.fill();
              });
            }
          }

          // Keep training samples at the same ~11 FPS rate used by live inference.
          // Sample recording is local to the camera loop and must not depend
          // on the prediction WebSocket being connected.
          if(record.current)frames.current.push(frame);

          if(socket.current?.readyState===WebSocket.OPEN&&now-sent.current>90){
            socket.current.send(JSON.stringify({type:'frame',frame}));
            sent.current=now;
          }

          count++;
          if(now-lastFps>1000){
            setFps(count);
            count=0;
            lastFps=now;
          }
        }
        raf.current=requestAnimationFrame(loop);
      };
      raf.current=requestAnimationFrame(loop);
      setStatus('بینایی ماشین آماده است؛ دست‌ها را مقابل دوربین قرار دهید.');
    }catch(error){
      setStatus(error instanceof Error?error.message:'راه‌اندازی دوربین ناموفق بود.');
      stop();
    }finally{
      setBusy(false);
    }
  };

  const begin=()=>{
    if(!on){
      setSampleStatus('ابتدا دوربین را فعال کنید.');
      return;
    }
    if(!label.trim()||!signerId.trim()||!consent){
      setSampleStatus('برچسب، شناسه اشاره‌کننده و رضایت لازم است.');
      return;
    }
    frames.current=[];
    record.current=true;
    setRecording(true);
    setSampleStatus('در حال ضبط؛ علامت را طبیعی و کامل اجرا کنید. پس از حدود ۲ تا ۴ ثانیه ضبط را متوقف کنید.');
  };

  const finish=async()=>{
    record.current=false;
    setRecording(false);
    const captured=frames.current;
    if(captured.length<8){
      setSampleStatus('نمونه کوتاه است؛ حداقل ۲ تا ۴ ثانیه ضبط کنید.');
      return;
    }
    try{
      const response=await fetch(API+'/api/v1/samples',{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({
          label:label.trim(),
          signer_id:signerId.trim(),
          consent,
          frames:captured
        })
      });
      const result=await response.json();
      if(!response.ok)throw Error(result.detail||'ذخیره نمونه ناموفق بود.');
      setSampleStatus('نمونه «'+result.label+'» ذخیره شد؛ '+result.hand_frames+' فریم دارای دست از '+result.frames+' فریم.');
      await refreshStats();
    }catch(error){
      setSampleStatus(error instanceof Error?error.message:'خطا در ذخیره نمونه.');
    }
  };

  const currentCount=stats.by_label[label.trim()]||0;

  return <main>
    <header>
      <div className="brand"><b>SignBridge</b><span>پل ارتباطی · آزمایشگاه زبان اشاره ایرانی</span></div>
      <span className={on?'online':'offline'}>{on?'دوربین فعال':'آماده شروع'}</span>
    </header>

    <section className="hero">
      <small>PERSIAN SIGN LANGUAGE · LIVE LAB</small>
      <h1>ارتباط، بدون مرز.</h1>
      <p>استخراج حرکات زنده و ساخت دیتاست برای آموزش تشخیص علامت‌های زبان اشاره ایرانی.</p>
    </section>

    <section className="grid">
      <div className="panel">
        <h2>دوربین زنده</h2>
        <div className="stage">
          <video ref={video} muted playsInline/>
          <canvas ref={canvas}/>
          {!on&&<div className="placeholder">برای شروع، دوربین را فعال کنید.</div>}
        </div>
        <button onClick={on?stop:start} disabled={busy}>{busy?'در حال راه‌اندازی…':on?'خاموش کردن دوربین':'فعال‌سازی دوربین'}</button>
        <p>{status}</p>
        <div className="stats">
          <span>{fps} FPS</span>
          <span>{hands} دست شناسایی‌شده</span>
          <span>{model?'مدل آموزش‌دیده بارگذاری شده':'مدل آموزش‌دیده موجود نیست'}</span>
        </div>
      </div>

      <div className="panel">
        <h2>زیرنویس فارسی</h2>
        <div className="prediction">{prediction}</div>
        <p>اطمینان مدل: {Math.round(confidence*100)}%</p>
        {topPredictions.length>0&&<div className="top-predictions">
          <span>سه احتمال برتر مدل</span>
          {topPredictions.slice(0,3).map((item,index)=><div key={item.label}>
            <span>{index+1}. {item.label}</span>
            <strong>{Math.round(item.confidence*100)}%</strong>
          </div>)}
        </div>}
        <div className="captions">
          {captions.length?captions.map((caption,index)=><p key={index}>{caption}</p>):'علامت‌های تأییدشده با اطمینان کافی اینجا نمایش داده می‌شوند.'}
        </div>
        <label><input type="checkbox" checked={sound} onChange={event=>setSound(event.target.checked)}/> پخش خودکار گفتار فارسی</label>
        <button className="secondary" onClick={()=>captions.length&&speak(captions.join('، '))}>پخش زیرنویس</button>
      </div>

      <div className="panel collect">
        <h2>ساخت دیتاست آموزشی</h2>
        <p>هر نمونه را با یک برچسب دقیق ضبط کن. علامت‌ها باید توسط فرد مسلط به زبان اشاره ایرانی تأیید شوند.</p>
        <div className="sample-fields">
          <label>برچسب علامت</label>
          <input value={label} onChange={event=>setLabel(event.target.value)} placeholder="مثلاً سلام"/>
          <div className="quick-labels">
            {SUGGESTED_LABELS.map(item=><button type="button" className="chip" key={item} onClick={()=>setLabel(item)}>{item}</button>)}
          </div>
          <label>شناسه اشاره‌کننده (بدون نام واقعی)</label>
          <input value={signerId} onChange={event=>setSignerId(event.target.value)} placeholder="مثلاً signer_01"/>
        </div>
        <label><input type="checkbox" checked={consent} onChange={event=>setConsent(event.target.checked)}/> رضایت دارم نقاط حرکتی من برای آموزش ذخیره شود.</label>
        {recording
          ?<button onClick={finish}>پایان ضبط و ذخیره نمونه</button>
          :<button className="secondary" disabled={!on} onClick={begin}>شروع ضبط نمونه</button>}
        <p>{sampleStatus}</p>
        <div className="dataset-progress">
          <div className="dataset-total"><strong>{stats.total}</strong><span>نمونه ذخیره‌شده</span></div>
          <div className="dataset-current">
            <div><span>نمونه‌های «{label||'—'}»</span><strong>{currentCount} / {stats.target_per_label}</strong></div>
            <div className="progress-track"><div className="progress-fill" style={{width:Math.min(100,currentCount/stats.target_per_label*100)+'%'}}/></div>
          </div>
          <div className="dataset-list">
            {Object.entries(stats.by_label).map(([name,count])=><span key={name}>{name}: {count}</span>)}
          </div>
        </div>
        <p className="hint">هدف اولیه: ۱۵ نمونه برای هر علامت، ترجیحاً از حداقل دو اشاره‌کننده. این تعداد فقط برای نمونه اولیه است و به‌تنهایی تضمین‌کننده دقت مدل نیست.</p>
      </div>
    </section>

    <footer>SignBridge MVP · ابزار پژوهشی محدود؛ ترجمه آزاد مکالمه هنوز پیاده‌سازی نشده است.</footer>
  </main>;
}
