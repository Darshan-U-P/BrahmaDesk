import {useEffect,useState} from "react";
import {AlertCircle,Download,ImagePlus} from "./Icons";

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
  if(failed)return <span className="chat-file" data-kind="diffusion" role="status"><AlertCircle size={20}/> Image unavailable for this profile.</span>;
  return <figure className="illustration photo-mount">
    {url ? <img src={url} width="512" height="512" alt="Generated locally with Stable Diffusion"/> :
      <div className="image-pending" role="status"><ImagePlus size={22}/> Opening image…</div>}
    <figcaption><span>512 × 512 · PNG</span>{url && <a href={url} download="Brahma-photo.png"><Download size={17}/>Save PNG</a>}</figcaption>
  </figure>;
}
