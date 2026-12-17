import {evaluateNet} from './figure7-run.js';
self.onmessage=({data})=>{
  const result=evaluateNet(data);
  self.postMessage(result,result.frames.map(f=>f.buffer));
};
