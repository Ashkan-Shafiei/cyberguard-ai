"""Verify inert, pinned local files against first-party Git and LFS metadata."""
import hashlib
from pathlib import Path
from cyberguard.common import load, dump, sha, require, cfg, now

PINS={
 "actor": ("HuggingFaceTB/SmolLM2-1.7B-Instruct","31b70e2e869a7173562077fd711b654946d38674","f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8","llama"),
 "judge": ("Qwen/Qwen2.5-1.5B-Instruct","989aa7980e4cf806f80c7fef2b1adb7bc71aa306","dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee","qwen2")}
def inspect(role):
    from safetensors import safe_open
    from transformers import AutoConfig,AutoTokenizer
    source,rev,weight,arch=PINS[role]
    folder=Path(cfg()[role+"_path"])
    m=load("private/v3/"+role+".json")
    require(m["id"]==source and m["sha"]==rev and m["license"]=="apache-2.0" and m["gated"] is False,"source")
    require(load(f"private/models/{role}_source.json")==dict(source=source,revision=rev),"pin")
    require(folder.absolute()==folder.resolve() and folder.stat().st_mode&0o077==0,"model location")
    expected=set("config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json merges.txt vocab.json".split())
    expected.update(["LICENSE"] if role=="judge" else "trainer_state.json train_results.json eval_results.json all_results.json special_tokens_map.json".split())
    hashes={}
    for p in sorted(folder.rglob("*")):
        require(not p.is_symlink() and p.resolve().is_relative_to(folder.resolve()),"symlink")
        if p.is_dir(): continue
        require(p.is_file() and not p.stat().st_mode&0o111,"unexpected file")
        name=p.relative_to(folder).as_posix()
        if name=="approval.json": continue
        h=sha(p)
        if name.startswith(".cache/huggingface/"):
            if name==".cache/huggingface/.gitignore":
                require(p.read_text().strip()=="*","cache marker")
            else:
                base=p.stem
                require(name==".cache/huggingface/download/"+p.name and base in expected,"cache path")
                if p.suffix==".metadata":
                    lines=p.read_text().splitlines()
                    require(lines[:2]==[rev,weight if base=="model.safetensors" else m["files"][base]["blobId"]] and len(lines)==3 and float(lines[2])>0,"download evidence")
                else: require(p.suffix==".lock" and p.stat().st_size==0,"unrecognized cache")
        else:
            require(name in expected,"unexpected payload")
            f=m["files"][name]
            require(p.stat().st_size==f["size"],"file size")
            if name=="model.safetensors":
                require(h==weight==f["lfs"]["sha256"],"weight mismatch")
                print(role,h,flush=True)
            else:
                blob=b"blob "+str(f["size"]).encode()+b"\x00"+p.read_bytes()
                require(hashlib.sha1(blob).hexdigest()==f["blobId"],"git object mismatch")
        hashes[name]=h
    require(expected<=hashes.keys(),"incomplete")
    for file in ("config.json","tokenizer_config.json"):
        require("auto_map" not in load(folder/file),"remote code")
    c=AutoConfig.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    require(c.model_type==arch,"unsupported model")
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    ids=[tok.encode(i,add_special_tokens=False) for i in "1234"]
    require(all(len(i)==1 for i in ids) and len(set(i[0] for i in ids))==4 and len(tok)<=c.vocab_size,"digit tokens")
    require(tok.apply_chat_template([dict(role="user",content="Select one number.")],add_generation_prompt=True),"template")
    with safe_open(folder/"model.safetensors",framework="pt",device="cpu") as f:
        keys=f.keys()
        require(f.get_slice("model.embed_tokens.weight").get_shape()==[c.vocab_size,c.hidden_size],"shape")
        require(all(f"model.layers.{i}.self_attn.q_proj.weight" in keys for i in range(c.num_hidden_layers)),"layers")
    return dict(approved=False,source=source,revision=rev,license=m["license"],sha256=hashes),dict(weight=weight,architecture=arch,tensors=len(keys),digits=ids,files=len(hashes),checked=now())
def run(folder,stage):
    summary={}
    for role in PINS:
        draft,summary[role]=inspect(role)
        dump(folder/(role+".draft.json"),draft)
    return dict(validated=True,**summary)
