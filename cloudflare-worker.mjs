// CP-ANALOG: fixed-source NOAA relay. No arbitrary URL proxy.
const files={AO:'z1000',NAO:'z500',PNA:'z500'};
const headers={'Access-Control-Allow-Origin':'*','Access-Control-Allow-Methods':'GET, OPTIONS','Access-Control-Allow-Headers':'Content-Type','X-Content-Type-Options':'nosniff'};
function reply(body,status=200,type='application/json; charset=utf-8',cache='no-store'){return new Response(body,{status,headers:{...headers,'Content-Type':type,'Cache-Control':cache}})}
export default {async fetch(request){
  const u=new URL(request.url);
  if(request.method==='OPTIONS')return new Response(null,{status:204,headers});
  if(request.method!=='GET')return reply(JSON.stringify({error:'GET only'}),405);
  if(u.pathname==='/'||u.pathname==='/health')return reply(JSON.stringify({ok:true,service:'cp-analog-noaa',routes:['/noaa/AO','/noaa/NAO','/noaa/PNA']}));
  const m=u.pathname.match(/^\/noaa\/(AO|NAO|PNA)$/);
  if(!m||u.search)return reply(JSON.stringify({error:'Unknown route'}),404);
  const k=m[1],target=`https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.${k.toLowerCase()}.cdas.${files[k]}.19500101_current.csv`;
  try{
    const r=await fetch(target,{redirect:'error',cf:{cacheEverything:true,cacheTtl:3600}});
    if(!r.ok)return reply(JSON.stringify({error:'NOAA upstream HTTP '+r.status}),502);
    const csv=await r.text();
    if(!csv.split(/\r?\n/,1)[0].toLowerCase().includes(k.toLowerCase()+'_index')||csv.length<1000)return reply(JSON.stringify({error:'Invalid NOAA CSV'}),502);
    return reply(csv,200,'text/csv; charset=utf-8','public, max-age=3600');
  }catch(e){return reply(JSON.stringify({error:'NOAA upstream unavailable'}),502)}
}};
