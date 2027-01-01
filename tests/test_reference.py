import math
import json
import subprocess
import sys
import unittest
from spark_muse.reference import *

class ReferenceTests(unittest.TestCase):
    def test_bf16_even_ties(self):
        self.assertEqual(bf16_bits(1.00390625),0x3f80)
        self.assertEqual(bf16_bits(1.01171875),0x3f82)
        self.assertEqual(bf16_bits(-0.0),0x8000)
        self.assertEqual(bf16_value(0x3f82),1.015625)
        for value in (math.inf, math.nan, 1e100):
            with self.assertRaises(ValueError):bf16_bits(value)
        with self.assertRaises(ValueError):bf16_value(0x7f80)
    def test_e2m1_and_scales(self):
        self.assertEqual([decode_e2m1(i) for i in range(8)],[0,.5,1,1.5,2,3,4,6])
        self.assertEqual(decode_e2m1(15),-6)
        self.assertEqual(decode_scale_e4m3(0x38),1)
        self.assertEqual(decode_scale_e4m3(0x01),2**-9)
        self.assertEqual(decode_scale_e4m3(0x7e),448)
        for code in (0x7f,0x80,-1):
            with self.assertRaises(ValueError):decode_scale_e4m3(code)
    def test_nibble_order_and_dot(self):
        packed=bytes.fromhex('1032547698badcfe')
        self.assertEqual(decode_nvfp4_block(packed,0x38),(0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6))
        self.assertEqual(nvfp4_dot(bytes([0x22])*8,bytes([0x44])*8,0x38,0x38),32)
        self.assertEqual(decode_nvfp4_block(bytes(8),0x38), (0.,)*16)
        with self.assertRaises(ValueError):decode_nvfp4_block(bytes(7),0x38)
    def test_storage_and_global_local_cache(self):
        a=plan('bf16',context=2048,sequences=1,bf16_params=1)
        b=plan('bf16',context=4096,sequences=1,bf16_params=1)
        q=plan('nvfp4',context=4096,sequences=1,bf16_params=1,nvfp4_params=16,nvfp4_tensors=1)
        self.assertEqual(b.local_kv_bytes,a.local_kv_bytes)
        self.assertEqual(b.global_kv_bytes,2*a.global_kv_bytes)
        self.assertEqual(q.global_kv_bytes,13*4096*288)
        self.assertEqual(q.weight_bytes,2+9+4)
        self.assertEqual(nvfp4_weight_payload(17,1),22)
        self.assertEqual(q.modeled_total_bytes,sum([q.weight_bytes,q.local_kv_bytes,q.global_kv_bytes,q.explicit_other_bytes]))
    def test_invalid_partition_and_bounds(self):
        for kwargs in ({'context':0},{'context':1_048_577},{'sequences':False},{'nvfp4_params':16},{'bf16_params':0}):
            with self.assertRaises(ValueError):plan('bf16',**({'context':2,'sequences':1,'bf16_params':1}|kwargs))
        with self.assertRaises(ValueError):nvfp4_weight_payload(16,0)
    def test_cli_actual_entrypoint(self):
        result=subprocess.run([sys.executable,'-m','spark_muse','plan','--variant','bf16','--context','4096'],capture_output=True,text=True,check=True)
        value=json.loads(result.stdout)
        self.assertEqual(value['weight_bytes'],59_200_000_000)
        self.assertIn('Synthetic',value['assumptions'])
        result=subprocess.run([sys.executable,'-m','spark_muse','plan','--variant','nvfp4','--context','4096'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)

if __name__=='__main__':unittest.main()
