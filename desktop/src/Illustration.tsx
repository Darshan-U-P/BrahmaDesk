import {useEffect,useState} from "react";
import {Download} from "lucide-react";

export const imageMarker = "[Brahma image]";

export default function GeneratedPhoto({endpoint}:{endpoint:string}){
  const [url,setUrl]=useState("");
  const [failed,setFailed]=useState(false);
  useEffect(()=>{
    let objectURL="";
    const controller=new AbortController();
    setFailed(false);setUrl("");
    fetch(endpoint,{signal:controller.signal}).then(async response=>{
      if(!response.ok)throw Error();
      const png=await response.blob();
      if(!controller.signal.aborted){
        objectURL=URL.createObjectURL(png);setUrl(objectURL);
      }
    }).catch(()=>{if(!controller.signal.aborted)setFailed(true)});
    return ()=>{controller.abort();if(objectURL)URL.revokeObjectURL(objectURL)};
  },[endpoint]);
  if(failed)return <span>Image unavailable for this profile.</span>;
  if(!url)return <span>Opening photo…</span>;
  return <div className="illustration">
    <img src={url} width="512" height="512" alt="Generated locally with Stable Diffusion"/>
    <a href={url} download="Brahma-photo.png"><Download size={16}/>Save PNG · 512 × 512</a>
  </div>;
}
