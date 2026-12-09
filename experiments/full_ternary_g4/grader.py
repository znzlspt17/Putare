"""WASI에서 모델 코드를 실행한다. host 디렉터리, 환경, 네트워크를 연결하지 않는다."""
import hashlib
import json
from pathlib import Path

WASM_SHA256='e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763'

class WasiGrader:
    def __init__(self, wasm_path, fuel=1500000000, memory_bytes=256*1024*1024):
        import wasmtime
        self.w=wasmtime; self.fuel=fuel; self.memory_bytes=memory_bytes
        binary=Path(wasm_path).read_bytes()
        if hashlib.sha256(binary).hexdigest()!=WASM_SHA256: raise ValueError('unexpected WASI Python hash')
        config=wasmtime.Config(); config.consume_fuel=True
        self.engine=wasmtime.Engine(config); self.module=wasmtime.Module(self.engine,binary)

    def grade(self, code, tests):
        if len(code)>50000 or len(tests)>100 or sum(len(x) for x in tests)>50000: return 'unsupported'
        # Python 프로세스의 명령 실행이 아니라 capability 없는 WASI 인스턴스에서 실행한다.
        program=('import sys,io\nsys.stdout=io.StringIO()\nns={}\nexec('+repr(code)+',ns)\n'
                 +'\n'.join('exec('+repr(t)+',ns)' for t in tests)
                 +"\nsys.__stdout__.write('PUTARE_WASI_COMPLETE\\n')\n")
        w=self.w; store=w.Store(self.engine); store.set_fuel(self.fuel); store.set_limits(memory_size=self.memory_bytes, instances=1, tables=4, memories=1)
        wasi=w.WasiConfig(); wasi.argv=['python','-c',program]
        output=[]; size=[0]
        def capture(data):
            size[0]+=len(data)
            if size[0]<=1024: output.append(bytes(data))
            return len(data)
        wasi.stdout_custom=capture; wasi.stderr_custom=lambda data: len(data)
        store.set_wasi(wasi); linker=w.Linker(self.engine); linker.define_wasi()
        # WASI poll은 연료를 소비하지 않고 오래 대기할 수 있어 명시적으로 차단한다.
        linker.allow_shadowing=True
        def deny(*args): raise w.Trap('disabled WASI blocking or network operation')
        for item in self.module.imports:
            if item.module=='wasi_snapshot_preview1' and (item.name=='poll_oneoff' or item.name.startswith('sock_')):
                linker.define_func(item.module,item.name,item.type,deny)
        try:
            instance=linker.instantiate(store,self.module); instance.exports(store)['_start'](store)
            return 'pass' if b''.join(output)==b'PUTARE_WASI_COMPLETE\n' else 'unsupported'
        except w.Trap as exc:
            return 'timeout' if 'fuel' in str(exc).lower() else 'fail'
        except w.ExitTrap: return 'fail'
        except w.WasmtimeError: return 'unsupported'
