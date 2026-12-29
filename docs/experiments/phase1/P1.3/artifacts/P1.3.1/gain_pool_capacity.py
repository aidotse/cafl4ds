"""What 9,000 more labelled clips for the gain test cost each stream: longest stream per path, the dusk limit of 10 degrees included."""
import copy,json,sys
from concurrent.futures import ProcessPoolExecutor
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from pathlib import Path
from cafl4ds.data.reservations import parse_request, reserve
from cafl4ds.data.video_plan import PathPlanner, Sampling, longest_stream, parse_path, stride_for
R=Path.cwd(); C=R/"cafl4ds/configs"
def source():
    with initialize_config_dir(str(C),version_base=None): return instantiate(compose("plan_video_stream").data)
ex=OmegaConf.to_container(OmegaConf.load(C/"build_catalogue.yaml").examples,resolve=True); T=ex["today"]; SC=["city street","highway","residential"]
OPT={"today":T,"today + 9,000 as they come":{**T,"gain_test":{"total":9000}},"today + 9,000 day and night":{**T,"gain_test":{"axes":{"timeofday":["daytime","night"]},"per_cell":4500}},"larger selection + 9,000 day and night":{**{k:v for k,v in ex["larger_selection"].items() if k!="breadth"},"gain_test":{"axes":{"timeofday":["daytime","night"]},"per_cell":4500}}}
def run(o):
    s=source(); clips=s.clips; r=reserve(clips,{k:parse_request(v) for k,v in OPT[o].items()},seed=0); us=[c for c in clips if c.usable]; pool=[c for c in us if c.session not in r.held_sessions]; out={"option":o,"left":len(pool),"share":round(len(pool)/len(us),3)}
    for p in ("fleet_day","fleet_day_uneven","weather_by_day","weather_by_weather","place_nyc_bay"):
        y=OmegaConf.to_container(OmegaConf.load(C/f"stream/path/{p}.yaml"),resolve=True)
        for lim in ((None,10) if p.startswith("fleet") else (None,)):
            z=copy.deepcopy(y)
            if lim: z["regimes"]["dusk"]["where"]["sun_elevation"]={"max":lim}
            for k in (1,4):
                pl=PathPlanner(pool,parse_path(z),Sampling(32,k,stride_for(5.0,s.stored_fps)),0,s.stored_fps); f=longest_stream(pl); out[f"{p}{' dusk<10' if lim else ''} k{k}"]=(round(f["frames"]/1000),f["runs_out"])
    return out
if __name__=="__main__":
    with ProcessPoolExecutor(4) as e: res=list(e.map(run,OPT))
    json.dump(res,open(Path(__file__).with_suffix(".json"),"w"),indent=1)
    for r in res: print(r)
    s=source(); from collections import Counter
    c=Counter((x.timeofday,x.weather) for x in s.clips if x.usable); print({k:v for k,v in c.items() if k[1] in("snowy","rainy")})
