import {simulate} from './score-math.js';
self.onmessage=({data})=>{
  const paths=simulate(data);
  self.postMessage(paths,paths.map(a=>a.buffer));
};
