"""Native NASM tests. Expected structures use offsets obtained from vendor C types."""
import ctypes as C
from functools import reduce
from operator import xor
import hashlib
import mmap
from pathlib import Path
import random
import struct
import sys

from oracle import FIELDS, oracle
from uvm_reference import compile_reference

layout, transport = oracle(sys.argv[2])
# fw_sections picks the signature section of the target libgpu.so was built for (radix3.asm).
# Offsets are for the pinned 610.43.02 gsp_ga10x.bin.
SIGNATURES = {"nvidia-ga10x": ("GA10x", 0x505e06e), "nvidia-ad10x": ("AD10x", 0x505d06e)}
TARGET = sys.argv[3] if len(sys.argv) > 3 else "nvidia-ga10x"
assert TARGET in SIGNATURES, f"no firmware signature expectation for TARGET={TARGET}"
lib = C.CDLL("build/libgpu.so")
rng = random.Random(6104302)


def buf(n, pattern=0):
    return (C.c_ubyte * n)(*([pattern] * n)) if pattern else (C.c_ubyte * n)()


def inp(data):
    return (C.c_ubyte * len(data)).from_buffer_copy(data)


def asm(name, *args):
    fn = getattr(lib, name)
    fn.restype = C.c_uint64
    fn.argtypes = [C.c_uint64] * len(args)
    return fn(*(arg if isinstance(arg, int) else C.addressof(arg) for arg in args))


def record(typ, values):
    out = bytearray(layout[typ][0])
    for field, value in values.items():
        offset, size = layout[f"{typ}.{field}"]
        block = value if isinstance(value, bytes) else value.to_bytes(size, "little")
        assert len(block) == size, field
        out[offset:offset + size] = block
    return bytes(out)


def compare(name, expected, *args):
    # Guard both ends and fill the output with poison so unwritten padding fails.
    target = buf(len(expected) + 32, 0xA5)
    asm(name, C.addressof(target) + 16, *args)
    assert bytes(target) == bytes([0xA5])*16 + expected + bytes([0xA5])*16, name
    print(f"PASS {name}: {len(expected)} bytes, including padding and both canaries")


def abi_tests():
    typ = "GspFwWprMeta"
    fields = FIELDS[typ].split()[2:25]
    values = {key: rng.getrandbits(64) for key in fields}
    data = struct.pack("<23QB", *values.values(), 1)
    magic = (layout['WPR_MAGIC_HI'][0] << 32) | layout['WPR_MAGIC_LO'][0]
    values.update(magic=magic, revision=layout['WPR_REV'][0], flags=1)
    compare("wpr_meta", record(typ, values), inp(data))
    for tag in (b"LOGINIT", b"RMARGS"):
        dma, size = 0x147668000, 0x2000
        compare("libos_region", record("LibosMemoryRegionInitArgument", dict(
            id8=int.from_bytes(tag, "big"), pa=dma, size=size, kind=1, loc=1)),
            inp(tag+b"\0"), dma, size)
    typ = "GSP_ARGUMENTS_CACHED"
    names = FIELDS[typ].split()
    pairs = rng.randbytes(64)
    values = dict(zip(names[:9], [0x81759000, 129, 4096, 0x41000, 16, 4096, 65536, 4, 12]))
    values.update({f: pairs[16*i:16*i+16] for i, f in enumerate(names[-4:])})
    compare("cached_args", record(typ, values), 0x81759000, inp(pairs))
    for typ, fn, fields in [
        ("GspSystemInfo", "system_info", FIELDS["GspSystemInfo"].split()[:-1]),
        ("NV_CHANNEL_ALLOC_PARAMS", "channel_params", FIELDS["NV_CHANNEL_ALLOC_PARAMS"].split())
    ]:
        values = {f: rng.randbytes(layout[f"{typ}.{f}"][1]) for f in fields}
        compare(fn, record(typ, values), inp(b"".join(values.values())))
    typ = "rpc_set_page_directory_v"
    values = dict(zip(FIELDS[typ].split(), [1,2,3,0x123457000,2,8,6,0,1,0xffffffff]))
    compare("set_page_directory", record(typ, values), inp(struct.pack("<3IQ2I",1,2,3,0x123457000,2,6)))
    inline = rng.randbytes(57)
    for name, typ, fields in [("rm_alloc", "rpc_gsp_rm_alloc_v", ["hClient","hParent","hObject","hClass","flags"]),
                              ("rm_control", "rpc_gsp_rm_control_v", ["hClient","hObject","cmd","rmapiRpcFlags","rmctrlFlags","rmctrlAccessRight"])]:
        values = {f:rng.getrandbits(32) for f in fields}
        packed = struct.pack("<"+"I"*len(values), *values.values()) + inline
        compare(name, record(typ, dict(**values, paramsSize=len(inline)))+inline, inp(packed), len(inline))
    expected = record("rpc_gsp_rm_control_v",dict(hClient=3,hObject=9,cmd=layout["BOOST"][0],paramsSize=8))
    expected += record("NV2080_CTRL_INTERNAL_PERF_BOOST_SET_PARAMS_2X", dict(flags=1,duration=550))
    compare("perf_boost", expected, 3, 9, 1, 550)
    typ = "GspLoadExecHsBinaryParams"
    event = rng.randbytes(layout[typ][0])
    header = record("rpc_message_header_v",dict(header_version=0x03000000,
        signature=0x43505256,length=112,function=layout["HS_EVENT"][0]))
    target = buf(82,0xA5)
    assert asm("hs_binary_event",inp(header+event),112,C.addressof(target)+1)
    assert bytes(target) == b"\xa5"+event+b"\xa5"
    assert not asm("hs_binary_event",inp(header+event),111,target)
    print("PASS HS event: all 80 bytes, truncated event rejected")
    region_type = "NV2080_CTRL_CMD_FB_GET_FB_REGION_FB_REGION_INFO"
    regions = b"".join(record(region_type, dict(base=i*8192,limit=i*8192+8191,
        reserved=i,regionTag=i%4)) for i in range(16))
    values = {"fbRegionInfoParams.numFBRegions":16,"fbRegionInfoParams.fbRegion":regions,
              "fb_length":24<<30,"bar1PdeBase":0x1000,"bar2PdeBase":0x3000,
              "hInternalClient":1,"hInternalDevice":2,"hInternalSubdevice":3,
              "fwWprLayoutOffset":struct.pack("<2Q",0x5100000,0x6000000)}
    static = inp(record("GspStaticConfigInfo",values))
    out = buf(64)
    assert asm("static_summary",static,len(static),out)
    assert struct.unpack("<8Q",out) == (24<<30,0x1000,0x3000,1,2,3,0x5100000,0x6000000)
    for i in range(16):
        p = asm("static_region",static,len(static),i)
        assert C.string_at(p,56) == regions[i*56:i*56+56]
    assert not asm("static_region",static,len(static),16)
    static[320]=17
    assert not asm("static_summary",static,len(static),out)
    print("PASS static config: 1600-byte response, all 16 regions and reservation summary")


def wire(body, func, tx, seq, status=0xffffffff):
    head = record("GSP_MSG_QUEUE_ELEMENT",dict(mctpHeader=transport.reference_mctp(),nvdmHeader=transport.reference_nvdm(),seqNum=tx))
    rpc = record("rpc_message_header_v",dict(header_version=0x03000000,signature=0x43505256,
        length=32+len(body),function=func,rpc_result=status,rpc_result_private=status,sequence=seq))
    data = bytearray(head+rpc+body)
    data.extend(bytes(-len(data)%8))
    checksum = reduce(xor,(v[0] for v in struct.iter_unpack("<I",data)),0)
    assert transport.reference_checksum(inp(data),48+len(body)) == checksum
    struct.pack_into("<I",data,8,checksum)
    return bytes(data)


def queue_tests():
    scratch = buf(65536)
    for length in (*range(17), 4047,4048,4049,65487,65488):
        body = rng.randbytes(length)
        expected = wire(body,103,0x10,0x20)
        n = asm("rpc_wire",scratch,inp(body),length,103,0x10,0x20)
        assert n==len(expected) and bytes(scratch[:n]) == expected
        assert asm("rpc_validate",scratch,n,0x10,103,0x20)
        scratch[8] ^= 1
        assert not asm("rpc_validate",scratch,n,0x10,103,0x20)
        assert not asm("rpc_validate",inp(expected),n-1,0x10,103,0x20)
    head = record("msgqTxHeader",dict(size=0x40000,msgSize=4096,msgCount=63,flags=1,rxHdrOff=32,entryOff=4096))
    compare("queue_init", head+bytes(4096-len(head)))
    tx,peer,out = buf(0x40000),buf(0x40000),buf(65536)
    for q in [tx, peer]:
        asm("queue_init", q)
    body= rng.randbytes(3*65488+9)
    payload=inp(body)
    cursor=inp(struct.pack("<QQ4I",C.addressof(payload),len(body),76,0xfffffffe,25,0))
    initial=wire(b"",72,0,0)
    assert asm("queue_push",tx,0,inp(initial),len(initial))==1
    assert not asm("queue_pop",tx,0,out,len(out))
    asm("queue_init",tx)
    peer[24]=64  # Firmware advertises a distinct aligned location for this test.
    assert asm('queue_header_valid',peer)
    tx[16]=peer[64]=62
    for i in range(4):
        n=asm("rpc_fragment",scratch,cursor)
        expected=wire(body[i*65488:(i+1)*65488],76 if not i else 71,(0xfffffffe+i)&0xffffffff,25+i)
        assert n==len(expected) and bytes(scratch[:n])==expected
        assert asm("queue_push",tx,peer,scratch,n)==(n+4095)//4096
        assert not asm("queue_pop",tx,peer,out,n-1)
        assert asm("queue_pop",tx,peer,out,n)==n and bytes(out[:n])==expected
    assert not asm("rpc_fragment",scratch,cursor)
    for _ in range(62):
        assert asm("queue_push",tx,peer,scratch,n)==1
    assert not asm("queue_push",tx,peer,scratch,n)
    for _ in range(62):
        assert asm("queue_pop",tx,peer,out,n)==n
    assert not asm("queue_pop",tx,peer,out,n)
    assert peer[32] == 0
    peer[20]=0
    assert not asm("queue_header_valid",peer)
    assert not asm("queue_push",tx,peer,scratch,n)
    for func,length,at in ((76,40,12),(103,32,16)):
        success=wire(bytes(length),func,9,11,0)
        assert asm("rpc_reply_ok",inp(success),len(success),9,func,11)
        for txseq,fn,seq in [(9,func+1,11),(9,func,13),(11,func,11)]:
            assert not asm("rpc_reply_ok",inp(success),len(success),txseq,fn,seq)
        err=bytearray(length)
        err[at]=8
        failed=wire(err,func,9,11,0)
        assert not asm("rpc_reply_ok",inp(failed),len(failed),9,func,11)
    print("PASS MCTP/NVDM full wire bytes, XOR fold, 63-slot wrap, full/empty, linked RX, continuation 71 and reply status")


def firmware_tests(path):
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        digest = hashlib.sha256(data).hexdigest()
        assert len(data)==84277400 and digest=="00da3fd9b41db8afd661c9dcec2a32a31d3c14b93e6d7112d4fb3f46876525ce"
        ref = C.c_ubyte.from_buffer(data)
        sections = (C.c_uint64*6)()
        assert asm("fw_sections",ref,len(data),sections)
        chip, signature = SIGNATURES[TARGET]
        assert tuple(sections)==(0x40,0x5053000,0x5053064,10,signature,4096)
        print(f"PASS {path}: {len(data):,} bytes SHA256={digest}; ELF image/version/{chip} signature {list(sections)}")
        for offset,value in [(40,b"\xff"*8),(62,b"\xff\xff"),(sections[2],b"X"),(0x505f3d8+64+24,b"\xff"*8)]:
            original=data[offset:offset+len(value)]
            data[offset:offset+len(value)] = value
            assert not asm("fw_sections",ref,len(data),sections)
            data[offset:offset+len(value)] = original
        assert not asm("fw_sections",ref,len(data)-1,sections)
        assert asm("fw_sections",ref,len(data),sections)
        image_offset,image_size=sections[:2]
        actual_count=(image_size+4095)//4096
        del ref
    for count in [1,512,513,actual_count,512*512+1]:
        leaves=(count+511)//512
        mids=(leaves+511)//512
        size=(1+mids+leaves)*4096
        base=0x801234000
        frames=(C.c_uint64*count)(*(0x123400000+(i*7)*4096 for i in range(count)))
        expected=bytearray(size)
        for i in range(mids):
            struct.pack_into("<Q",expected,i*8,base+(1+i)*4096)
        for i in range(leaves):
            struct.pack_into("<Q",expected,4096+i*8,base+(1+mids+i)*4096)
        start=(1+mids)*4096
        expected[start:start+count*8]=bytes(frames)
        table=buf(size)
        assert asm("radix3_build",table,size,base,frames,count)==size
        assert bytes(table)==expected
        if count==actual_count:
            with open(path,"rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
                digest=hashlib.sha256()
                target=hashlib.sha256(memoryview(data)[image_offset:image_offset+image_size]).digest()
                slots={address:i for i,address in enumerate(frames)}
                for i in range(count):
                    middle=struct.unpack_from("<Q",table,(i>>18)*8)[0]-base
                    leaf=struct.unpack_from("<Q",table,middle+((i>>9)&511)*8)[0]-base
                    address=struct.unpack_from("<Q",table,leaf+(i&511)*8)[0]
                    source_page=image_offset+slots[address]*4096
                    digest.update(data[source_page:min(source_page+4096,image_offset+image_size)])
                assert digest.digest()==target
                print("PASS actual .fwimage reconstructed through all three DMA levels, SHA256="+digest.hexdigest())
        assert not asm("radix3_build",table,size-1,base,frames,count)
        frames[-1]+=1
        assert not asm("radix3_build",table,size,base,frames,count)
        print(f"PASS Radix3 {count:,} scatter frames / {leaves} leaf / {mids} middle / 1 root: all {size:,} bytes")


def vbios_tests():
    # Three chained PCI images. The intervening 512-byte EFI image creates a
    # nonzero expansion adjustment for the Falcon table and v3 descriptor.
    rom=bytearray(4096)
    for offset,pages,kind,last in [(0,1,0,0),(512,1,3,0),(1024,6,0xe0,128)]:
        rom[offset:offset+2]=b"\x55\xaa"
        struct.pack_into("<H",rom,offset+24,32)
        pcir=offset+32
        rom[pcir:pcir+4]=b"PCIR"
        struct.pack_into("<H",rom,pcir+10,24)
        struct.pack_into("<H",rom,pcir+16,pages)
        struct.pack_into("BB",rom,pcir+20,kind,last)
    rom[64:76]=struct.pack("<4sHHHBB",b"NPDE",0x101,12,1,0,0)
    bit=96
    rom[bit:bit+12]=struct.pack("<H4sH4B",0xb8ff,b"BIT\0",0x100,12,8,1,0)
    rom[bit+11]=(-sum(rom[bit:bit+12]))&255
    struct.pack_into("<BBHI",rom,bit+12,0x70,2,4,160)
    struct.pack_into("<I",rom,160,608)   # table at 1120
    struct.pack_into("<6B",rom,1120,1,6,6,2,3,44)
    struct.pack_into("<BBI",rom,1126,0x45,1,0)
    struct.pack_into("<BBI",rom,1132,0x85,1,768)
    desc=1280
    ds=44+384
    struct.pack_into("<9IHBBHH",rom,desc,(ds<<16)|0x301,1024,64,128,0,256,0,0,768,1,7,1,1,0)
    dmem=desc+ds+256
    struct.pack_into("<4B",rom,dmem+128,1,4,8,2)
    struct.pack_into("<4I",rom,dmem+132,2,0,4,160)
    struct.pack_into("<IHHII",rom,dmem+160,0,3,64,256,48)
    view=inp(rom)
    out=(C.c_uint64*5)()
    assert asm("vbios_fwsec",view,len(view),out)
    assert tuple(out)==(96,1280,1708,dmem,128)
    original=bytes(view)
    assert asm("fwsec_frts",C.addressof(view)+dmem,768,128,0x5ffe00000)
    expected=bytearray(original)
    mapper = layout["FALCON_APPLICATION_INTERFACE_DMEM_MAPPER_V3.init_cmd"][0]
    struct.pack_into("<I",expected,dmem+160+mapper,layout["FRTS_CMD"][0])
    read = record("FWSECLIC_READ_VBIOS_DESC",dict(version=1,size=24,flags=layout["FRTS_FLAGS"][0]))
    frts = record("FWSECLIC_FRTS_REGION_DESC",dict(version=1,size=20,frtsRegionOffset4K=0x5ffe00,
        frtsRegionSize=layout["FRTS_PAGES"][0],frtsRegionMediaType=layout["FRTS_MEDIA"][0]))
    cmd = record("FWSECLIC_FRTS_CMD",dict(readVbiosDesc=read,frtsRegionDesc=frts))
    expected[dmem+256:dmem+256+len(cmd)] = cmd
    assert bytes(view)==expected
    for offset,val in [(0,0),(32,0),(bit+11,255),(1132,0x45),(desc+1,2),(desc+39,7)]:
        variant=bytearray(rom)
        variant[offset]=val
        assert not asm("vbios_fwsec",inp(variant),len(variant),out)
    assert not asm("vbios_fwsec",inp(rom),4095,out)
    damaged=bytearray(rom[dmem:dmem+768])
    struct.pack_into("<I",damaged,168,755)
    copy=inp(damaged)
    assert not asm("fwsec_frts",copy,768,128,0x5ffe00000)
    assert bytes(copy)==damaged
    args=(C.c_uint64*8)(24<<30,0,0,0,24576,0x5053000,129<<20,1<<20)
    placements=(C.c_uint64*8)()
    assert asm("wpr_layout",placements,args)
    assert tuple(placements)==(0x5fff00000,0x5fff00000,0x5ffe00000,0x5ffdfa000,
                               0x5fada0000,0x5f2c00000,0x5f2b00000,0x5f2a00000)
    print("PASS VBIOS PCIR/NPDE chain, BIT checksum, Falcon 0x70, v3 FWSEC, full FRTS command; WPR",
          " ".join(hex(x) for x in placements))
    args[0]=1<<20
    assert not asm("wpr_layout",placements,args)
    for gib in (8,10,12,24,43,48):    # 10 GiB + 1 B and 43 GiB sit on MiB steps
        for fb in (gib<<30,(gib<<30)-(1<<20),(gib<<30)+1):
            per_gib=(96<<10)*-(-fb//(1<<30))         # 96 KiB per started GiB
            want=((22+8+96)<<20)+-(-per_gib//(1<<20))*(1<<20)
            assert asm("gsp_fw_heap_size",fb)==want,(fb,want)
    assert [asm("gsp_fw_heap_size",g<<30)>>20 for g in (8,12,24,48)]==[127,128,129,131]
    print("PASS R610 GSP heap size: 8/12/24/48 GiB -> 127/128/129/131 MiB, MiB-step edges")


def mmu_tests(root):
    uvm=compile_reference(root)
    for table_ap in (1,2):
        for policy in (0,1):
            tables=buf(16*4096)
            dma=0x123400000
            ctx=(C.c_uint64*6)(C.addressof(tables),dma,16,0,table_ap,policy)
            assert asm("gmmu_init",ctx)
            va_base=0x89abcd000000
            expected=bytearray(len(tables))
            mapped=[]
            for j,(size,pa,ap,vol) in enumerate([(12,0x112345000,0,1),(12,0x1689abcdef000,2,0),
                                                   (21,0x8600000,0,0),(21,0x12340000000,2,1)]):
                va=va_base+(j*4096 if j<2 else (j<<21))
                assert asm("gmmu_map",ctx,va,pa,size,ap,vol)
                mapped.append((va,pa,size,ap))
                assert uvm.ref_depth(1<<size)==(4 if size==12 else 3)
                for depth,shift in enumerate((47,38,29)):
                    ptr=uvm.ref_pde(dma+(depth+1)*4096,table_ap==2,False)
                    if not policy:
                        ptr=(ptr&~8)|32
                    struct.pack_into("<Q",expected,depth*4096+((va>>shift)&511)*8,ptr)
                dual=3*4096+((va>>21)&255)*16
                leaf=uvm.ref_pte(pa,ap==2,vol)
                if size==12:
                    ptr=uvm.ref_pde(dma+4*4096,table_ap==2,True)
                    struct.pack_into("<QQ",expected,dual,0 if policy else 32,ptr if policy else ptr&~8)
                    struct.pack_into("<Q",expected,4*4096+((va>>12)&511)*8,leaf)
                else:
                    struct.pack_into("<QQ",expected,dual,leaf,0)
                assert bytes(tables)==expected
                for delta in (0,1,0xabc,(1<<size)-1):
                    out=(C.c_uint64*3)()
                    assert asm("gmmu_walk",ctx,va+delta,out)
                    assert tuple(out)==(pa+delta,ap,1<<size)
            before=bytes(tables)
            assert not asm("gmmu_map",ctx,va_base,0,21,0,0)
            assert not asm("gmmu_map",ctx,va_base+(2<<21),0,12,0,0)
            assert not asm("gmmu_map",ctx,1<<48,0,12,0,0)
            assert not asm("gmmu_map",ctx,0,1<<37,12,0,0)
            assert not asm("gmmu_walk",ctx,0,out)
            ctx[2]=ctx[3]
            assert not asm("gmmu_map",ctx,0x3000,0,12,2,0)
            assert bytes(tables)==before
            print(f"PASS GA102 VA->PA: table aperture {table_ap}, policy {policy}, 4 KiB and 2 MiB FB/SYSMEM; "
                  f"all {len(tables):,} bytes compared with Clang UVM-derived reference")


if __name__ == "__main__":
    abi_tests()
    queue_tests()
    firmware_tests(sys.argv[1])
    vbios_tests()
    mmu_tests(sys.argv[2])
    print("OFFLINE SUITE PASS")
