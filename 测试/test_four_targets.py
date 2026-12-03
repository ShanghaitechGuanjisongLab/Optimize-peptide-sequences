"""四靶标扫描的离线回归测试；不提交作业、不访问生产数据库写路径。"""

import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class FourTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="pepopt-four-test-")
        cls.root = Path(cls.tmp.name)
        cls.原靶标配置 = os.environ.get("PEPOPT_TARGET_CONFIG")
        cls.原状态目录 = os.environ.get("TASKCTL_STATE")
        os.environ["TASKCTL_STATE"] = str(cls.root / "任务状态")
        cls.测试配置 = cls.root / "靶标配置.json"
        cls.测试配置.write_text(json.dumps({"启用靶标": ["HTR1A", "ASIC1A"]}), encoding="utf-8")
        os.environ["PEPOPT_TARGET_CONFIG"] = str(cls.测试配置)
        os.environ["PEPOPT_DB_ROOT"] = str(cls.root / "newdb")
        os.environ["PEPOPT_RESULTS_DIR"] = str(cls.root / "newdb" / "af3_results")
        os.environ["PEPOPT_MSA_CACHE"] = str(cls.root / "msa")
        os.environ["PEPOPT_PARTITION"] = "bme_gpu"
        os.environ["PEPOPT_ACCOUNT"] = "liuzhen1"
        import 小肽公共库 as common
        import 小肽数据库 as db
        import 小肽优化_无限 as inf
        import 小肽优化_本地集群 as loc
        import 小肽优化_节点内 as node
        import 小肽模板 as templates
        cls.common, cls.db, cls.inf = common, db, inf
        cls.loc, cls.node, cls.templates = loc, node, templates

    @classmethod
    def tearDownClass(cls):
        if cls.原状态目录 is None:
            os.environ.pop("TASKCTL_STATE", None)
        else:
            os.environ["TASKCTL_STATE"] = cls.原状态目录
        if cls.原靶标配置 is None:
            os.environ.pop("PEPOPT_TARGET_CONFIG", None)
        else:
            os.environ["PEPOPT_TARGET_CONFIG"] = cls.原靶标配置
        cls.tmp.cleanup()

    def test_template_alignment_and_single_chain(self):
        payload = self.templates.load()
        align = payload["alignment"]
        self.assertEqual(align["aligned_query_residues"], 526)
        self.assertEqual(align["identical_residues"], 517)
        template = payload["template"]
        self.assertEqual(len(template["queryIndices"]), 526)
        tables = self.templates._parse_cif(template["mmcif"])
        fields, atoms = tables["_atom_site"]
        chains = {r[fields.index("_atom_site.label_asym_id")] for r in atoms}
        self.assertEqual(chains, {"A"})
        self.assertGreater(len(atoms), 1000)

    def test_乘积只计算HTR1A和ASIC1A(self):
        row = {"iptm_htr1a": 0.9, "iptm_bin1": 0.8,
               "iptm_unc13c": 0.7, "iptm_asic1a": 0.6}
        self.assertEqual(self.db.PRODUCT_TARGETS, ("HTR1A", "ASIC1A"))
        self.assertAlmostEqual(self.db.objective_product(row), 0.9 * 0.6)
        del row["iptm_bin1"], row["iptm_unc13c"]
        self.assertAlmostEqual(self.db.objective_product(row), 0.9 * 0.6)
        del row["iptm_asic1a"]
        self.assertIsNone(self.db.objective_product(row))

    def test_汇总复用的排名保持完整性排序和合法零分(self):
        import 查看前五 as 排名

        评分表 = {"s1": {"iptm_htr1a": 0.9, "iptm_asic1a": 0.3}, "s2": {"iptm_htr1a": 0.7, "iptm_asic1a": 0.8}, "s3": {"iptm_htr1a": 0.8, "iptm_asic1a": 0.0}, "missing": {"iptm_htr1a": 0.99}, "invalid": {"iptm_htr1a": 0.99, "iptm_asic1a": float("nan")}}
        with patch.object(self.db, "load_database", return_value=评分表):
            self.assertEqual([项[1] for 项 in 排名.读取排名()], ["s2", "s1", "s3"])
            self.assertEqual([项[1] for 项 in 排名.读取排名(按HTR1A=True)], ["s1", "s3", "s2"])

    def test_独立前五只输出序列和靶标分量不输出乘积样本列(self):
        import 查看前五 as 排名

        乘积记录 = [(0.56, "s000", {"peptide": self.common.SEQ_202, "obj_n": 999}, [0.7, 0.8])]
        靶标记录 = {"HTR1A": [(0.9, "sH", {"peptide": self.common.FIXED_A + "SEQH"}, [0.9, None])],
                    "ASIC1A": [(0.8, "s000", {"peptide": self.common.SEQ_202}, [0.7, 0.8])]}
        with patch.object(排名, "读取排名", return_value=乘积记录) as 读取, \
                patch.object(排名, "读取靶标排名", side_effect=lambda 靶标: 靶标记录[靶标]), \
                patch.object(排名, "TARGETS", ("HTR1A", "ASIC1A")), patch("sys.argv", ["查看前五.py"]), patch("builtins.print") as 打印:
            排名.main()
        输出行 = [调用.args[0].strip() for 调用 in 打印.call_args_list]
        表头列表 = [行 for 行 in 输出行 if 行.startswith("排名")]
        self.assertEqual(len(表头列表), 3)
        for 表头 in 表头列表:
            self.assertEqual(表头.split(), ["排名", "可变区", "HTR1A", "ASIC1A"])
        排序行 = [行 for 行 in 输出行 if 行.startswith("排序：")]
        self.assertEqual(len(排序行), 3)
        self.assertIn("HTR1A × ASIC1A 乘积", 排序行[0])
        self.assertIn("HTR1A ipTM", 排序行[1])
        self.assertIn("ASIC1A ipTM", 排序行[2])
        self.assertIn("SEQH", "\n".join(输出行))
        self.assertNotIn(self.common.FIXED_A + "SEQH", "\n".join(输出行))
        self.assertIn("-", next(行 for 行 in 输出行 if "SEQH" in 行))
        self.assertEqual(输出行[-1].split(), ["1", self.common.ORIG_TAIL, "0.70", "0.80"])
        读取.assert_called_once_with()

    def test_独立前五显示原始序列各靶标配分(self):
        import 查看前五 as 排名

        评分表 = {"s202": {"peptide": self.common.SEQ_202, "iptm_htr1a": 0.6, "iptm_asic1a": None}}
        with patch.object(self.db, "load_database", return_value=评分表), \
                patch.object(排名, "读取排名", return_value=[]), \
                patch.object(排名, "读取靶标排名", return_value=[]), \
                patch.object(排名, "TARGETS", ("HTR1A", "ASIC1A")), \
                patch("sys.argv", ["查看前五.py"]), patch("builtins.print") as 打印:
            排名.main()
        原始行 = next(调用.args[0].strip() for 调用 in 打印.call_args_list if 调用.args[0].strip().startswith("原始序列："))
        self.assertEqual(排名.原始序列, self.common.SEQ_202)
        self.assertEqual(原始行, f"原始序列：{self.common.FIXED_A}|{self.common.ORIG_TAIL} | HTR1A ipTM：0.60 | ASIC1A ipTM：-")

    def test_单靶标榜纳入其他靶标缺分的记录(self):
        import 查看前五 as 排名

        评分表 = {"s1": {"iptm_htr1a": 0.9}, "s2": {"iptm_htr1a": 0.7, "iptm_asic1a": 0.8}, "invalid": {"iptm_htr1a": float("nan")}}
        with patch.object(self.db, "load_database", return_value=评分表), patch.object(排名, "TARGETS", ("HTR1A", "ASIC1A")):
            self.assertEqual([项[1] for 项 in 排名.读取靶标排名("HTR1A")], ["s1", "s2"])
            self.assertEqual([项[1] for 项 in 排名.读取靶标排名("ASIC1A")], ["s2"])

    def test_乘积榜首CIF导出包含可变区和各靶标分数(self):
        import 导出榜首CIF as 导出

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tag = "s92e1b9b9"
            记录 = [(0.2176, tag, {"var": "SPWDVFCS", "peptide": self.common.FIXED_A + "SPWDVFCS"}, (0.64, 0.34))]
            for target in ("HTR1A", "ASIC1A"):
                结果目录 = root / "结果" / f"{tag}_{target.lower()}"
                结果目录.mkdir(parents=True)
                (结果目录 / f"{tag}_{target.lower()}_model.cif").write_text(f"data_{tag}_{target}\n", encoding="utf-8")
            with patch.object(导出.db, "PRODUCT_TARGETS", ("HTR1A", "ASIC1A")), patch.object(导出.db, "canonical_dir", side_effect=lambda 标签, 靶标: root / "结果" / f"{标签}_{靶标.lower()}"):
                导出记录 = 导出.导出榜首(root / "输出", 记录)
            预期名称 = "排名01_SPWDVFCS_HTR1A-ipTM0.6400_ASIC1A-ipTM0.3400_s92e1b9b9_HTR1A.cif"
            self.assertEqual([项["文件名"] for 项 in 导出记录], [预期名称, 预期名称.replace("_HTR1A.cif", "_ASIC1A.cif")])
            self.assertEqual((root / "输出" / 预期名称).read_text(encoding="utf-8"), "data_s92e1b9b9_HTR1A\n")
            with (root / "输出" / "导出清单.csv").open(encoding="utf-8-sig", newline="") as 文件:
                清单 = list(csv.DictReader(文件))
            self.assertEqual([(项["可变区"], 项["靶标"], 项["ipTM"]) for 项 in 清单], [("SPWDVFCS", "HTR1A", "0.64"), ("SPWDVFCS", "ASIC1A", "0.34")])

    def test_榜首CIF默认导出到当前工作目录(self):
        import 导出榜首CIF as 导出

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            记录 = (0.2176, "s92e1b9b9", {"var": "SPWDVFCS"}, (0.64, 0.34))
            with patch("pathlib.Path.cwd", return_value=root), patch.object(导出, "导出榜首", return_value=[]) as 复制, patch.object(导出.排名, "读取排名", return_value=[记录]), patch("sys.argv", ["导出榜首CIF.py", "--条数", "1"]), patch("builtins.print"):
                导出.main()
            复制.assert_called_once_with(root, [记录])

    def test_汇总前五固定区仅输出一次且表中只显示可变区(self):
        import 信息汇总 as 汇总

        可变区列表 = ["ASPFDVVCS", "KSPFDVVCS"]
        前五 = {"数据库": "只读库", "启用靶标": ["HTR1A", "ASIC1A"], "齐全记录数": 2, "记录": [{"排名": 编号, "序列": self.common.FIXED_A + 可变区, "分量": {"HTR1A": 0.7, "ASIC1A": 0.3}, "乘积": 0.21, "样本数": 5} for 编号, 可变区 in enumerate(可变区列表, 1)]}
        数据 = {"查询时间": "2026-11-12", "前五": 前五, "运行靶标": [], "Slurm等待": [], "HQ等待": [], "错误": {}}
        原数据 = json.dumps(数据)
        文本 = 汇总.格式化汇总(数据)
        self.assertEqual(文本.count(self.common.FIXED_A), 1)
        self.assertIn("固定区：" + self.common.FIXED_A, 文本)
        self.assertIn("可变区", 文本)
        for 可变区 in 可变区列表:
            self.assertIn(可变区, 文本)
            self.assertNotIn(self.common.FIXED_A + 可变区, 文本)
        self.assertEqual(json.dumps(数据), 原数据)

    def test_前五样本数显示实际结果且不依赖统计完成(self):
        import 信息汇总 as 汇总

        记录 = [(0.3, "new", {"obj_n": None}, [0.6, 0.5]), (0.2, "partial", {"obj_n": 3}, [0.5, 0.4]), (0.1, "history", {"obj_n": 8}, [0.5, 0.2])]
        结果数 = {"new": {"HTR1A": 5, "ASIC1A": 5}, "partial": {"HTR1A": 6, "ASIC1A": 5}, "history": {"HTR1A": 2, "ASIC1A": 2}}
        with patch.object(汇总.排名, "读取排名", return_value=记录), patch.object(汇总.排名.db, "extract_sample_iptms", side_effect=lambda 目录, 靶标: [0.0] * 结果数[Path(目录).name.rsplit("_", 1)[0]][靶标]):
            前五 = 汇总.读取前五()
        self.assertEqual([行["样本数"] for 行 in 前五["记录"]], [5, 5, 8])
        self.assertIn("样本", 汇总.格式化汇总({"查询时间": "测试", "前五": 前五, "运行靶标": [], "Slurm等待": [], "HQ等待": [], "错误": {}}))

    def test_汇总运行表包含CPU任务且GPU任务保留显存(self):
        import 信息汇总 as 汇总

        def 作业(编号, 名称, GPU数, 状态):
            return {"info": {"id": 编号, "name": 名称, "task_stats": {状态: 1}}, "tasks": [{"id": 0, "state": 状态, "worker": 2}], "submits": [{"array": {"priority": 21, "resources": [{"resources": [{"resource": "gpus", "request": {"Compact": GPU数 * 10000}}, {"resource": "gpumem", "request": {"显存范围": [220000, 440000]}}] if GPU数 else [{"resource": "cpus", "request": {"Compact": 10000}}]}]}}]}

        详情 = [作业(1, "sp61-C搜索", 0, "running"), 作业(2, "s000_asic1a_s42", 1, "running"), 作业(3, "s001_asic1a", 1, "waiting")]
        工作者 = [{"id": 2, "allocation": {"id": "slurm40"}, "configuration": {"hostname": "node40", "resources": {"resources": [{"name": "gpus", "kind": "list", "values": ["0"]}, {"name": "gpumem", "kind": "sum", "size": 400000}]}}}]
        调用 = []

        def 查询(*参数):
            调用.append(参数)
            return [项["info"] for 项 in 详情] if 参数[1] == "list" and 参数[0] == "job" else 工作者 if 参数[0] == "worker" else 详情

        快照 = 汇总.读取HQ快照(查询, 查询分区=lambda: {"slurm40": "bme_gpu"})
        self.assertEqual(len(快照["运行靶标"]), 2)
        self.assertEqual((快照["运行靶标"][0]["靶标"], 快照["运行靶标"][0]["每卡显存GiB"]), ("CPU任务", None))
        self.assertEqual((快照["运行靶标"][1]["节点"], 快照["运行靶标"][1]["靶标"], 快照["运行靶标"][1]["每卡显存GiB"]), ("node40", "ASIC1A", 40))
        self.assertEqual(快照["运行靶标"][1]["分区"], "bme_gpu")
        self.assertEqual([项["作业号"] for 项 in 快照["等待任务"]], [3])
        self.assertEqual(调用, [("job", "list", "--all"), ("job", "info", "1,2,3"), ("worker", "list")])

    def test_汇总运行表按Slurm分配显示分区而非节点(self):
        import 信息汇总 as 汇总

        self.assertEqual(汇总.读取分配分区(lambda 参数: "100|bme_gpupub\n101|bme_gpu"), {"100": "bme_gpupub", "101": "bme_gpu"})
        前五 = {"数据库": "只读库", "启用靶标": ["HTR1A", "ASIC1A"], "齐全记录数": 0, "记录": []}
        记录 = {"节点": "node40", "分区": "bme_gpu", "每卡显存GiB": 40, "靶标": "ASIC1A", "HQ作业号": 1, "任务名": "s000_asic1a", "Slurm作业号": "101"}
        数据 = {"查询时间": "2026-11-13", "前五": 前五, "运行靶标": [记录], "Slurm等待": [], "HQ等待": [], "错误": {}}
        原数据 = json.dumps(数据)
        文本 = 汇总.格式化汇总(数据)
        运行表 = 文本.split("二、计算中的靶标及分区", 1)[1].split("三、Slurm", 1)[0]
        self.assertIn("分区", 运行表.splitlines()[1])
        self.assertIn("bme_gpu", 运行表)
        self.assertNotIn("node40", 运行表)
        self.assertEqual(json.dumps(数据), 原数据)

    def test_汇总Slurm候选节点区分显卡型号和排除约束(self):
        import 信息汇总 as 汇总

        def 运行(参数):
            if 参数[0] == "squeue":
                return "100|elastic|gpu|gpu:1|8|32G|5-00:00:00|QOSMaxJobsPerUserLimit|N/A\n101|cky|gpu|gpu:A10040GB:1|8|64G|8:00:00|Priority|2026-11-13T01:00:00"
            if 参数[-1] == "100":
                return "JobId=100 ReqNodeList=(null) ExcNodeList=small SchedNodeList=large"
            if 参数[-1] == "101":
                return "JobId=101 ReqNodeList=(null) ExcNodeList=(null)"
            if 参数[1:3] == ["show", "hostnames"]:
                return {"small": "small", "large": "large"}[参数[-1]]
            return "NodeName=small Partitions=gpu Gres=gpu:V10032GB:4 State=IDLE\nNodeName=large Partitions=gpu Gres=gpu:A10080GB:4 State=MIXED\nNodeName=medium Partitions=gpu Gres=gpu:A10040GB:4 State=MIXED\nNodeName=drained Partitions=gpu Gres=gpu:A10040GB:4 State=IDLE+DRAIN\nNodeName=other Partitions=other Gres=gpu:A10080GB:4 State=IDLE"

        记录 = 汇总.读取Slurm等待(运行)
        self.assertEqual(记录[0]["候选节点"], ["large", "medium"])
        self.assertEqual(记录[0]["每卡显存档位GiB"], [40, 80])
        self.assertEqual(记录[0]["调度锁定"], ["large"])
        self.assertEqual(记录[0]["预计开始"], "未知")
        self.assertEqual(记录[1]["候选节点"], ["medium"])
        self.assertEqual(记录[1]["每卡显存档位GiB"], [40])
        文本 = 汇总.格式化Slurm等待(记录)
        self.assertIn("申请显存(GiB/卡)", 文本)
        self.assertIn("40/80(未限定单档)", 文本)
        self.assertIn("锁定:large", 文本)
        self.assertNotIn("drained", 文本)
        self.assertNotIn("GPU数", 文本.splitlines()[0])
        self.assertNotIn("GPU请求", 文本.splitlines()[0])

    def test_汇总Slurm仅非单GPU时显示数量并区分未知显存(self):
        import 信息汇总 as 汇总

        基础 = {"Slurm作业号": "100", "作业名": "elastic", "分区": "gpu", "GPU数": 1, "每卡显存档位GiB": [80], "显存档位未知": False, "候选节点": ["node80"], "预计开始": "未知", "等待原因": "Priority"}
        for GPU数 in (0, 2):
            with self.subTest(GPU数=GPU数):
                记录 = dict(基础, GPU数=GPU数, 每卡显存档位GiB=[], 显存档位未知=True)
                文本 = 汇总.格式化Slurm等待([基础, 记录])
                self.assertIn("GPU数", 文本.splitlines()[0])
                self.assertIn("CPU" if GPU数 == 0 else "未知", 文本)
        self.assertIn("没有 Slurm 排队作业", 汇总.格式化Slurm等待([]))

    def test_汇总某项失败仍保留其他三表且不当成空队列(self):
        import 信息汇总 as 汇总

        def 失败(*参数):
            raise RuntimeError("HQ服务离线")

        前五 = {"数据库": "只读库", "启用靶标": ["HTR1A", "ASIC1A"], "齐全记录数": 0, "记录": []}
        结果 = 汇总.生成汇总(查询HQ=失败, 查询Slurm=lambda: [], 查询排名=lambda: 前五)
        self.assertEqual(结果["前五"], 前五)
        self.assertEqual(结果["Slurm等待"], [])
        self.assertIsNone(结果["HQ等待"])
        文本 = 汇总.格式化汇总(结果)
        self.assertTrue(all(标题 in 文本 for 标题 in ("一、当前前五", "二、计算中的靶标及分区", "三、Slurm 层等待分配", "四、HQ 层等待任务")))
        self.assertIn("查询失败：HQ服务离线", 文本)
        self.assertNotIn("HQ 当前没有等待任务", 文本)

    def test_靶标配置是唯一名单且无效时拒绝运行(self):
        with tempfile.TemporaryDirectory() as 目录:
            配置路径 = Path(目录) / "靶标配置.json"
            for 名单 in (["HTR1A", "ASIC1A"], ["HTR1A", "BIN1", "UNC13C", "ASIC1A"]):
                配置路径.write_text(json.dumps({"启用靶标": 名单}), encoding="utf-8")
                self.assertEqual(self.db.读取启用靶标(str(配置路径)), tuple(名单))
                环境 = dict(os.environ, PEPOPT_TARGET_CONFIG=str(配置路径), PEPOPT_TARGETS="HTR1A,UNC13C")
                结果 = subprocess.run([os.sys.executable, str(ROOT / "小肽数据库.py"), "靶标"], env=环境, capture_output=True, text=True, check=True)
                self.assertEqual(结果.stdout.strip(), ",".join(名单))
            for 名单 in ([], ["HTR1A", "HTR1A"], ["HTR1A", "UNKNOWN"], ["ASIC1A"], "HTR1A", ["HTR1A", 1]):
                with self.subTest(名单=名单):
                    配置路径.write_text(json.dumps({"启用靶标": 名单}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        self.db.读取启用靶标(str(配置路径))

    def test_同步补齐缺失样本统计且保留已有补采计数(self):
        with tempfile.TemporaryDirectory() as 目录, patch.dict(os.environ, {"PEPOPT_DB_ROOT": 目录, "PEPOPT_RESULTS_DIR": str(Path(目录) / "af3_results")}):
            self.db.paths(ensure=True)

            def 写结果(标签, 靶标, 评分):
                目录路径 = Path(self.db.canonical_dir(标签, 靶标))
                目录路径.mkdir(parents=True, exist_ok=True)
                (目录路径 / f"{标签}_{靶标.lower()}_summary_confidences.json").write_text(json.dumps({"iptm": 评分, "chain_pair_iptm": [[0.0, 评分, 评分, 评分]]}), encoding="utf-8")
                for 编号 in range(5):
                    样本目录 = 目录路径 / f"seed-1_sample-{编号}"
                    样本目录.mkdir()
                    (样本目录 / "summary_confidences.json").write_text(json.dumps({"iptm": 评分, "chain_pair_iptm": [[0.0, 评分, 评分, 评分]]}), encoding="utf-8")

            self.db.register_sequence("new", self.common.ORIG_TAIL, self.common.SEQ_202)
            写结果("new", "HTR1A", 0.5)
            写结果("new", "ASIC1A", 0.35)
            self.db.register_sequence("fixed", "SPVDAVCS", self.common.FIXED_A + "SPVDAVCS")
            self.db.upsert_result("fixed", "HTR1A", 0.6)
            self.db.upsert_result("fixed", "ASIC1A", 0.3)
            self.db.register_sequence("old", "SPVDVVAS", self.common.FIXED_A + "SPVDVVAS")
            self.db.upsert_result("old", "HTR1A", 0.7)
            写结果("old", "HTR1A", 0.7)
            写结果("old", "ASIC1A", 0.3)
            from 小肽统计 import BetaFit
            拟合 = BetaFit()
            拟合.add_many([0.21] * 35)
            拟合.extra_used = 25
            拟合.climb_done = 1
            self.db.save_obj_stats("old", 拟合)
            with self.db.写锁():
                self.db.upsert_result("old", "HTR1A", 0.7)
            结果 = self.inf.seq_sample.同步缺失统计(exclude_jobs=set())
            self.assertEqual(结果["新增基础结果"], 4)
            self.assertEqual(结果["补齐统计"], 1)
            当前 = self.db.load_database()
            self.assertEqual(当前["new"]["obj_n"], 5)
            self.assertEqual(当前["old"]["obj_n"], 35)
            self.assertEqual(当前["old"]["obj_climb"], 1)
            self.assertIsNone(当前["fixed"]["obj_n"])
            self.assertEqual(self.inf.seq_sample.同步缺失统计(exclude_jobs=set())["补齐统计"], 0)
            self.assertEqual(self.db.load_database()["old"]["obj_n"], 35)

    def test_汇总先同步在途排除后读取且同步失败不显示旧计数(self):
        import 信息汇总 as 汇总

        前五 = {"数据库": "同步库", "启用靶标": ["HTR1A", "ASIC1A"], "齐全记录数": 0, "记录": []}
        运行记录 = {"任务名": "running_asic1a", "分区": "bme_gpu", "每卡显存GiB": 32, "靶标": "ASIC1A", "HQ作业号": 1, "Slurm作业号": "100"}
        等待记录 = {"作业号": 2, "任务名": "waiting_asic1a", "CPU数": 1, "等待任务数": 1, "资源方案": 1, "GPU数": 1, "每卡显存下限GiB": 22, "每卡显存上限GiB": 44, "优先级": 1, "妥协优先级": 0}
        快照 = {"运行靶标": [运行记录], "等待任务": [等待记录]}
        调用 = []
        with patch.object(汇总, "读取HQ快照", return_value=快照), patch.object(汇总, "读取Slurm等待", return_value=[]), patch.object(汇总, "读取前五", side_effect=lambda: 调用.append("读取排名") or 前五):
            def 同步(exclude_jobs):
                调用.append(("同步", exclude_jobs))
                return {"新增基础结果": 1, "补齐统计": 1, "无随机样本因子": 0}
            结果 = 汇总.生成汇总(同步=同步)
            self.assertEqual(调用, [("同步", {"running_asic1a", "waiting_asic1a"}), "读取排名"])
            self.assertIn("补齐统计 1 条", 汇总.格式化汇总(结果))
        with patch.object(汇总, "读取HQ快照", side_effect=RuntimeError("HQ离线")):
            同步 = Mock()
            结果 = 汇总.生成汇总(同步=同步, 查询排名=Mock(), 查询无在途作业=lambda: False)
            同步.assert_not_called()
            self.assertIsNone(结果["前五"])
            self.assertIn("HQ 状态未知", 结果["错误"]["前五"])
        with patch.object(汇总, "读取HQ快照", side_effect=RuntimeError("HQ离线")), patch.object(汇总, "读取前五", return_value=前五):
            同步 = Mock(return_value={"新增基础结果": 0, "补齐统计": 3, "无随机样本因子": 0})
            结果 = 汇总.生成汇总(同步=同步, 查询无在途作业=lambda: True)
            同步.assert_called_once_with(exclude_jobs=set())
            self.assertEqual(结果["前五"], 前五)

    def test_主表包含截断记录时拒绝覆盖(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"PEPOPT_DB_ROOT": directory}):
            self.db.upsert_result("s000", "HTR1A", 0.8)
            master = Path(self.db.paths()["master_csv"])
            with master.open("a", encoding="utf-8") as stream:
                stream.write("s001,\n")
            before = master.read_bytes()
            with self.assertRaisesRegex(ValueError, "主表存在不完整记录"):
                self.db.upsert_result("s002", "HTR1A", 0.6)
            self.assertEqual(master.read_bytes(), before)

    def test_切换口径备份旧统计并保留暂停靶标(self):
        with tempfile.TemporaryDirectory() as 目录, patch.dict(os.environ, {"PEPOPT_DB_ROOT": 目录, "PEPOPT_RESULTS_DIR": str(Path(目录) / "af3_results")}):
            for 靶标, 评分 in (("HTR1A", 0.9), ("ASIC1A", 0.6), ("BIN1", 0.8), ("UNC13C", 0.7)):
                self.db.upsert_result("s000", 靶标, 评分, peptide=self.common.SEQ_202)
            self.db.upsert_result("s001", "HTR1A", 0.8, peptide=self.common.SEQ_202)
            self.db.upsert_result("s002", "HTR1A", 0.8, peptide=self.common.SEQ_202)
            self.db.upsert_result("s002", "ASIC1A", 0.5, peptide=self.common.SEQ_202)
            旧记录 = self.db._read_csv(self.db.paths()["master_csv"], self.db.MASTER_FIELDS)
            for 行 in 旧记录:
                行.update({"obj_n": "99", "obj_sum": "12", "obj_max": "0.3024", "obj_pool": "[0.3]", "obj_climb": "1"})
            self.db._rewrite_master(旧记录)
            因子 = ({"ASIC1A": [0.4, 0.5]}, {"HTR1A": 0.9})
            所有因子 = {"s000": 因子, "s002": ({"HTR1A": [0.9, 0.6], "ASIC1A": [0.6, 0.9]}, {})}
            with patch.object(self.inf.seq_sample, "collect_product_factors", side_effect=lambda 标签, 行: 所有因子.get(标签)):
                结果 = self.db.重建乘积口径()
            现值 = self.db.load_database()
            self.assertEqual(现值["s000"]["obj_n"], 3)
            self.assertAlmostEqual(现值["s000"]["obj_max"], 0.54)
            self.assertAlmostEqual(现值["s000"]["obj_sum"], 1.35)
            self.assertEqual(现值["s000"]["iptm_bin1"], 0.8)
            self.assertEqual(现值["s000"]["iptm_unc13c"], 0.7)
            self.assertIsNone(现值["s001"]["objective_product"])
            self.assertIsNone(现值["s001"]["obj_n"])
            self.assertAlmostEqual(现值["s002"]["objective_product"], 0.54)
            self.assertAlmostEqual(现值["s002"]["score_htr1a"], 0.1)
            备份 = self.db._read_csv(str(Path(结果["备份目录"]) / "peptide_database.csv"), self.db.MASTER_FIELDS)
            self.assertEqual(备份[0]["obj_n"], "99")
            self.assertEqual(json.loads((Path(目录) / "乘积口径.json").read_text())["靶标"], ["HTR1A", "ASIC1A"])

    def test_启动检查只在名单变化时重建统计(self):
        with tempfile.TemporaryDirectory() as 目录, patch.dict(os.environ, {"PEPOPT_DB_ROOT": 目录}):
            with patch.object(self.db, "重建乘积口径") as 重建:
                self.assertIsNone(self.db.确保乘积口径())
                重建.assert_not_called()
                Path(self.db.paths()["master_csv"]).write_text("tag\n", encoding="utf-8")
                标记路径 = Path(目录) / "乘积口径.json"
                标记路径.write_text(json.dumps({"靶标": list(self.db.PRODUCT_TARGETS)}), encoding="utf-8")
                self.assertIsNone(self.db.确保乘积口径())
                重建.assert_not_called()
                标记路径.write_text(json.dumps({"靶标": ["HTR1A", "BIN1", "UNC13C", "ASIC1A"]}), encoding="utf-8")
                self.db.确保乘积口径()
                重建.assert_called_once_with()

    def test_只改一份配置即可同步Python作业和排名(self):
        with tempfile.TemporaryDirectory() as 目录:
            根目录 = Path(目录)
            项目 = 根目录 / "项目"
            项目.mkdir()
            (项目 / "小肽数据库.py").symlink_to(ROOT / "小肽数据库.py")
            配置路径 = 项目 / "靶标配置.json"
            假环境 = 根目录 / "conda.sh"
            假环境.write_text("conda() { :; }\n", encoding="utf-8")
            工具目录 = 根目录 / "bin"
            工具目录.mkdir()
            (工具目录 / "python").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
            (工具目录 / "python").chmod(0o755)
            守护目录 = 根目录 / "任务中间层"
            守护目录.mkdir()
            (守护目录 / "任务守护.sh").write_text('#!/bin/bash\n"$TASKCTL_PYTHON" -c \'import json,os,sys; print(json.dumps({"靶标":os.environ["PEPOPT_TARGETS"],"参数":sys.argv[1:]}))\' "$@"\n', encoding="utf-8")
            数据库目录 = 根目录 / "数据库"
            with patch.dict(os.environ, {"PEPOPT_DB_ROOT": str(数据库目录)}):
                self.db._rewrite_master([{"tag": "s000", "peptide": "SEQ_A", "iptm_htr1a": "0.9", "iptm_asic1a": "0.6"}, {"tag": "s001", "peptide": "SEQ_B", "iptm_htr1a": "0.8", "iptm_asic1a": "0.7", "iptm_bin1": "0.5", "iptm_unc13c": "0.5"}])
            探针 = "import json; import 小肽数据库 as 数据库; import 小肽优化_无限 as 无限; import 小肽优化_节点内 as 节点; import 小肽优化_BO as 贝叶斯; import 小肽序贯采样 as 采样; print(json.dumps([list(数据库.PRODUCT_TARGETS),无限.DEFAULT_TARGETS,节点.DEFAULT_TARGETS,贝叶斯.ACTIVE_TARGETS,list(采样.PRODUCT_TARGETS)]))"
            for 名单 in (["HTR1A", "ASIC1A"], ["HTR1A", "BIN1", "UNC13C", "ASIC1A"]):
                with self.subTest(名单=名单):
                    配置路径.write_text(json.dumps({"启用靶标": 名单}), encoding="utf-8")
                    环境 = dict(os.environ, PEPOPT_TARGET_CONFIG=str(配置路径), PEPOPT_TARGETS="HTR1A,UNKNOWN", PEPOPT_DB_ROOT=str(数据库目录), PEPOPT_WORK_DIR=str(项目), PEPOPT_CONDA_SH=str(假环境), TASKCTL_PYTHON=os.sys.executable, CUDA_VISIBLE_DEVICES="0", PATH=str(工具目录) + os.pathsep + os.environ["PATH"])
                    结果 = subprocess.run([os.sys.executable, "-c", 探针], cwd=ROOT, env=环境, capture_output=True, text=True, check=True)
                    self.assertEqual(json.loads(结果.stdout), [名单, ",".join(名单), ",".join(名单), 名单, 名单])
                    作业 = subprocess.run(["bash", str(ROOT / "作业脚本" / "AF3循环作业.sh")], cwd=ROOT, env=环境, capture_output=True, text=True, check=True)
                    启动 = json.loads(作业.stdout.splitlines()[-1])
                    self.assertEqual(启动["靶标"], ",".join(名单))
                    self.assertNotIn("--targets", 启动["参数"][-1])
                    展示 = subprocess.run([os.sys.executable, str(ROOT / "查看前五.py")], cwd=ROOT, env=环境, capture_output=True, text=True, check=True)
                    self.assertIn(" × ".join(名单) + " 乘积", 展示.stdout)
                    self.assertIn(f"靶标齐全记录：{2 if len(名单) == 2 else 1} 条", 展示.stdout)
                    表头 = next(行 for 行 in 展示.stdout.splitlines() if 行.startswith("排名"))
                    for 靶标 in self.db.TARGETS_ALL:
                        self.assertEqual(靶标 in 表头, 靶标 in 名单)

    def test_four_target_package_and_template(self):
        cycle = self.root / "cycle"
        targets = ["ASIC1A", "HTR1A", "BIN1", "UNC13C"]
        n, skipped = self.node.prepare_cycle([self.common.SEQ_202], targets, str(cycle))
        self.assertEqual(n, 4, skipped)
        self.assertFalse(skipped)
        jobs = {p.stem.rsplit("_", 1)[-1].upper(): json.loads(p.read_text())
                for p in cycle.glob("*.json")}
        self.assertEqual(set(jobs), set(targets))
        asic = jobs["ASIC1A"]["sequences"][1]["protein"]
        self.assertEqual(asic["id"], ["B", "C", "D"])
        self.assertEqual(asic["templates"], [self.templates.load()["template"]])
        self.assertEqual(jobs["UNC13C"]["sequences"][1]["protein"]["id"], ["B"])
        for name, job in jobs.items():
            path = cycle / (job["name"] + ".json")
            tokens = self.loc.estimate_tokens(str(path))
            self.assertLessEqual(tokens, self.loc.GPU_MAX_TOKENS)
            if name == "ASIC1A":
                self.assertEqual(tokens, 1597)
            if name == "UNC13C":
                self.assertGreater(tokens, 2048)
        self.assertEqual(self.inf.DEFAULT_TARGETS, "HTR1A,ASIC1A")

    def test_生产输入不生成暂停靶标(self):
        with tempfile.TemporaryDirectory() as 目录:
            n, skipped = self.node.prepare_cycle([self.common.SEQ_202], self.db.PRODUCT_TARGETS, 目录)
            self.assertEqual(n, 2, skipped)
            self.assertEqual({路径.stem.rsplit("_", 1)[-1] for 路径 in Path(目录).glob("*.json")}, {"htr1a", "asic1a"})

    def test_msa_preserves_explicit_template(self):
        spec = importlib.util.spec_from_file_location("msa缓存", ROOT / "af3适配" / "msa缓存.py")
        msa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(msa)
        sequence = self.common.ASIC1A_SEQ
        msa.save(sequence, ">q\n" + sequence, "", [{"mmcif": "automatic"}])
        job = self.common.create_af3_json(
            self.common.SEQ_202, sequence, "asic",
            **self.inf.target_af3_options("ASIC1A"))
        path = self.root / "msa.json"
        path.write_text(json.dumps(job))
        hit, miss = msa.embed([str(path)])
        self.assertEqual((hit, miss), (1, 1))  # 肽链不在测试缓存中
        protein = json.loads(path.read_text())["sequences"][1]["protein"]
        self.assertEqual(protein["unpairedMsa"], ">q\n" + sequence)
        self.assertEqual(protein["templates"], [self.templates.load()["template"]])

    def test_custom_template_missing_msa_fails(self):
        spec = importlib.util.spec_from_file_location("msa缓存2", ROOT / "af3适配" / "msa缓存.py")
        msa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(msa)
        job = self.common.create_af3_json(
            self.common.SEQ_202, self.common.ASIC1A_SEQ, "asic-no-msa",
            **self.inf.target_af3_options("ASIC1A"))
        path = self.root / "no-msa.json"
        path.write_text(json.dumps(job))
        with self.assertRaisesRegex(RuntimeError, "显式结构模板缺少"):
            msa.embed([str(path)])

    def test_slurm_command_requests_a100_80gb(self):
        cmd, _ = self.loc.build_loop_job_cmd(self.inf.PRODUCT_TARGETS, 2)
        self.assertIn("--partition=bme_gpu", cmd)
        self.assertIn("--account=liuzhen1", cmd)
        self.assertIn("--gres=gpu:NVIDIAA10080GBPCIe:1", cmd)
        export = next(x for x in cmd if x.startswith("--export="))
        self.assertIn("PEPOPT_TARGETS=HTR1A+ASIC1A", export)
        self.assertIn("PEPOPT_GPU_MAX_TOKENS=5120", export)
        self.assertIn("PEPOPT_FLASH_ATTN=triton", export)

    def test_isolated_bootstrap_excludes_old_asic_and_stats(self):
        archive = self.root / "archive"
        archive.mkdir()
        old_fields = self.db.MASTER_FIELDS
        old = {c: "" for c in old_fields}
        old.update({"tag": "sold", "peptide": self.common.SEQ_202,
                    "var_region": self.common.ORIG_TAIL,
                    "iptm_htr1a": "0.9", "iptm_bin1": "0.8",
                    "iptm_asic1a": "0.99", "obj_n": "5", "obj_max": "0.7"})
        with (archive / "peptide_database.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=old_fields)
            w.writeheader()
            w.writerow(old)
        with (archive / "sequences.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.db.SEQREG_FIELDS)
            w.writeheader()
            w.writerow({"tag": "sold", "var_region": self.common.ORIG_TAIL,
                        "peptide": self.common.SEQ_202, "first_seen": "old"})
        # 用独立空目录作为当前库，避免共享 PEPOPT_DB_ROOT 里已有 sequences.csv 触发防覆盖守卫
        with tempfile.TemporaryDirectory() as 新库目录, patch.dict(os.environ, {"PEPOPT_DB_ROOT": 新库目录}):
            result = self.db.initialize_four_target_campaign(str(archive))
            self.assertTrue(result["initialized"])
            rows = self.db.load_database()
            self.assertEqual(len(rows), 1)
            row = next(iter(rows.values()))
            self.assertEqual(row["iptm_htr1a"], 0.9)
            self.assertEqual(row["iptm_bin1"], 0.8)
            self.assertIsNone(row["iptm_asic1a"])
            self.assertIsNone(row["obj_n"])
            self.assertIsNone(self.db.objective_product(row))
            self.assertEqual(self.db.refresh_best(), [])

    def test_summary_fallback_and_backlog_limit(self):
        old_root = os.environ["PEPOPT_DB_ROOT"]
        archive = self.root / "summary-archive"
        result_root = archive / "af3_results"
        result_root.mkdir(parents=True)
        with (archive / "sequences.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.db.SEQREG_FIELDS)
            w.writeheader()
            w.writerow({"tag": "sold2", "var_region": self.common.ORIG_TAIL,
                        "peptide": self.common.SEQ_202, "first_seen": "old"})
        for target in ("htr1a", "bin1", "asic1a"):
            directory = result_root / f"sold2_{target}"
            directory.mkdir()
            (directory / f"sold2_{target}_summary_confidences.json").write_text(json.dumps({
                "iptm": 0.99, "ranking_score": 0.8,
                "chain_pair_iptm": [[0.0, 0.75, 0.65, 0.55],
                                    [0.75, 0.0, 0.9, 0.9]]}))
        try:
            os.environ["PEPOPT_DB_ROOT"] = str(self.root / "fallback-new")
            result = self.db.initialize_four_target_campaign(str(archive))
            self.assertEqual(result["archived_rows"], 1)
            self.assertIn("summary_confidences", result["value_source"])
            row = next(iter(self.db.load_database().values()))
            self.assertEqual(row["iptm_htr1a"], 0.75)
            self.assertEqual(row["iptm_bin1"], 0.75)
            self.assertIsNone(row["iptm_asic1a"])  # 旧 ASIC1A 明确不复用
            cycle = self.root / "limited-backlog"
            nseq, ntask = self.node.drain_backlog(
                self.inf.PRODUCT_TARGETS, str(cycle), 1)
            self.assertEqual((nseq, ntask), (1, 1))
            self.assertEqual({p.stem.rsplit("_", 1)[-1] for p in cycle.glob("*.json")},
                             {"asic1a"})
        finally:
            os.environ["PEPOPT_DB_ROOT"] = old_root

    def test_backlog_prioritizes_existing_target_product(self):
        目标靶标 = ("HTR1A", "BIN1", "UNC13C", "ASIC1A")
        cases = (
            ("gap_beats_low_product_leftover",
             (("s000", (0.99, 0.1), True), ("s100", (0.8, 0.8), False)), "s100"),
            ("high_product_leftover",
             (("s000", (0.99, 0.1), False), ("s100", (0.8, 0.8), True)), "s100"),
            ("tie_by_tag",
             (("s020", (0.5, 0.8), False), ("s010", (0.8, 0.5), False)), "s010"),
            ("zero_before_unscored",
             (("s000", (None, None), False), ("s100", (0.0, 0.8), False)), "s100"),
            ("multiply_only_existing_factors",
             (("s000", (0.8, 0.8), False), ("s100", (0.75, None), False)), "s100"),
        )
        for label, records, expected_tag in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with patch.dict(os.environ, {"PEPOPT_DB_ROOT": str(root / "db")}):
                    self.db.paths(ensure=True)
                    for index, (tag, scores, leftover) in enumerate(records):
                        variable = self.common.ORIG_TAIL[:-1] + "ACDEFG"[index]
                        peptide = self.common.FIXED_A + variable
                        self.db.register_sequence(tag, variable, peptide)
                        for target, score in zip(("HTR1A", "BIN1"), scores):
                            if score is not None:
                                self.db.upsert_result(tag, target, score,
                                                      peptide=peptide, var=variable)
                        if leftover:
                            canonical = self.db.canonical_dir(tag, "ASIC1A")
                            os.makedirs(canonical, exist_ok=True)
                            self.loc.write_input_json(
                                peptide, self.common.ASIC1A_SEQ, f"{tag}_asic1a",
                                canonical, **self.inf.target_af3_options("ASIC1A"))
                    selected_row = self.db.load_database().get(expected_tag, {})
                    missing = sum(selected_row.get(f"iptm_{target.lower()}") is None for target in 目标靶标)
                    全库缺口 = {"HTR1A": sum(scores[0] is None for _, scores, _ in records), "BIN1": sum(scores[1] is None for _, scores, _ in records), "UNC13C": len(records), "ASIC1A": len(records)}
                    cycle = root / "cycle"
                    priorities = {}
                    selected = self.node.drain_backlog(目标靶标, str(cycle), 1, task_priorities=priorities)
                    self.assertEqual(selected, (1, missing))
                    files = list(cycle.glob("*.json"))
                    self.assertEqual({path.stem.split("_", 1)[0] for path in files},
                                     {expected_tag})
                    self.assertEqual(priorities,
                                     {path.stem: self.node.RESAMPLE_PRIORITY + 全库缺口[path.stem.rsplit("_", 1)[1].upper()]
                                      for path in files})
                    for tag, scores, leftover in records:
                        if tag != expected_tag:
                            self.assertFalse((Path(self.db.canonical_dir(tag, "UNC13C"))
                                              / "input.json").exists())

    def test_af3_maintenance_pause_reports_safe_boundary(self):
        spec = importlib.util.spec_from_file_location("af3_maintenance", ROOT / "af3适配" / "af3任务.py")
        adapter = importlib.util.module_from_spec(spec)
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            spec.loader.exec_module(adapter)
            requested = Path(directory) / "af3-drain.requested"
            requested.write_text("maintenance")

            def release_pause(seconds):
                ready = json.loads(Path(str(requested) + ".ready").read_text())
                self.assertEqual(ready["pid"], os.getpid())
                self.assertEqual(ready["host"], os.uname().nodename)
                requested.unlink()

            with patch.object(adapter.time, "sleep", side_effect=release_pause) as wait:
                adapter.pause_at_batch_boundary()
            wait.assert_called_once_with(1)

    def test_af3_submission_declares_gpu_memory(self):
        spec = importlib.util.spec_from_file_location("af3_tasks", ROOT / "af3适配" / "af3任务.py")
        tasks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tasks)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tag = self.db.resolve_tag(self.common.ORIG_TAIL)
            for target, memory in (("HTR1A", "5:10"), ("BIN1", "6.5:13"),
                                   ("ASIC1A", "22:44"), ("UNC13C", "32.5:65")):
                with self.subTest(target=target):
                    path = root / f"{target.lower()}.json"
                    name = f"{tag}_{target.lower()}"
                    path.write_text(json.dumps(self.common.create_af3_json(
                        self.common.SEQ_202, self.inf.TARGET_SEQS[target], name,
                        target_copies=self.inf.TARGET_COPIES.get(target, 1))))
                    with patch.dict(os.environ, {"PEPOPT_MSA_PIPELINE": "0"}), \
                            patch.object(tasks, "gen_task", return_value=str(root)), \
                            patch.object(tasks.subprocess, "run") as submit:
                        submit.return_value.stdout = "ID=17"
                        submit.return_value.stderr = ""
                        submit.return_value.returncode = 0
                        self.assertEqual(tasks.submit(str(path), {}, str(root)), name)
                        arguments = submit.call_args.args[0]
                        self.assertEqual(arguments[arguments.index("--name") + 1], name)
                        self.assertEqual(arguments[arguments.index("--gpu-memory") + 1], memory)
                        self.assertEqual(arguments[arguments.index("--cpus") + 1], "1")
                        下限, 上限 = tasks.显存需求范围(str(path), {})
                        self.assertEqual(下限 * 2, 上限)
            path = root / "htr1a.json"
            payload = json.loads(path.read_text())
            payload.update(name=f"{tag}_htr1a_s2", modelSeeds=[2])
            path.write_text(json.dumps(payload))
            with patch.dict(os.environ, {"PEPOPT_AF3_CPUS": "2", "PEPOPT_MSA_PIPELINE": "0"}), \
                    patch.object(tasks, "gen_task", return_value=str(root)), \
                    patch.object(tasks.subprocess, "run") as submit:
                submit.return_value.stdout = "ID=18"
                submit.return_value.stderr = ""
                submit.return_value.returncode = 0
                self.assertEqual(tasks.submit(str(path), {}, str(root)), payload["name"])
                arguments = submit.call_args.args[0]
                self.assertEqual(arguments[arguments.index("--cpus") + 1], "2")
                tasks.submit(str(path), {}, str(root), cpus=4)
                arguments = submit.call_args.args[0]
                self.assertEqual(arguments[arguments.index("--cpus") + 1], "4")
                tasks.submit(str(path), {}, str(root), cpus=0)
                arguments = submit.call_args.args[0]
                self.assertEqual(arguments[arguments.index("--cpus") + 1], "0.1")
            invalid = root / "invalid.json"
            invalid.write_text('{"sequences": []}')
            with self.assertRaises(ValueError):
                tasks.minimum_gpu_memory(str(invalid))

    def test_首次MSA为CPU任务且GPU等待完成事件(self):
        tasks = self.node.load_hq_adapter()
        import MSA预处理 as pipeline
        workers = [{"id": 1, "ended": None, "configuration": {"resources": {"resources": [{"name": "cpus", "kind": "range", "start": 0, "end": 7}, {"name": "gpus", "kind": "list", "values": ["0"]}]}}},
                   {"id": 2, "ended": None, "configuration": {"resources": {"resources": [{"name": "cpus", "kind": "range", "start": 0, "end": 7}, {"name": "gpus", "kind": "list", "values": ["0"]}]}}}]
        jobs = [{"id": 90, "task_stats": {"running": 1}}]
        details = [{"submits": [{"array": {"resources": [{"resources": [{"resource": "cpus", "request": {"Compact": 10000}}, {"resource": "gpus", "request": {"Compact": 10000}}]}]}}], "tasks": [{"state": "running", "worker": 2}]}]

        def 查询(*参数, **kwargs):
            return workers if 参数[0] == "worker" else jobs if 参数[1] == "list" else details

        with patch.object(pipeline, "hq", side_effect=查询):
            self.assertEqual(pipeline.free_cpu_capacity(), {1: 7, 2: 7})
            self.assertEqual(pipeline.msa_cpu_count(), 7)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"PEPOPT_DB_ROOT": directory, "TASKCTL_STATE": directory}):
            root = Path(directory)
            env = self.node.build_runner_env(str(root))
            inputs = []
            for target in ("HTR1A", "ASIC1A"):
                path = root / f"snew_{target.lower()}.json"
                path.write_text(json.dumps(self.common.create_af3_json(self.common.SEQ_202, self.inf.TARGET_SEQS[target], path.stem, **self.inf.target_af3_options(target))))
                inputs.append(str(path))
            msa_name = pipeline._msa_name(self.common.SEQ_202)
            msa_jobs = []

            def 提交或查询(*参数, **kwargs):
                if 参数[0] == "worker":
                    return []
                if 参数[0] == "job" and 参数[1] == "info":
                    return [{"info": {"id": 500, "task_stats": {"waiting": 1}}, "id": 500, "submits": [{"array": {"resources": [{"resources": [{"resource": "cpus", "request": {"Compact": 7000}}]}], "program": {"cwd": str(root), "stdout": str(root / "out"), "stderr": str(root / "err"), "args": ["/bin/true"]}}}]}]
                if 参数[0] == "job":
                    return msa_jobs
                self.assertEqual(参数[0], "submit")
                msa_jobs.append({"id": 500, "name": msa_name, "task_stats": {"waiting": 1}})
                return "500"

            with patch.object(pipeline.cache, "load", return_value=None), \
                    patch.object(pipeline, "msa_cpu_count", return_value=7), \
                    patch.object(pipeline, "hq", side_effect=提交或查询) as 提交:
                names = [tasks.submit(path, env, str(root)) for path in inputs]
                self.assertEqual(names, [Path(path).stem for path in inputs])
                提交调用 = [调用 for 调用 in 提交.call_args_list if 调用.args[0] == "submit"]
                self.assertEqual(len(提交调用), 1)
                self.assertEqual({调用.args[调用.args.index("--name") + 1] for 调用 in 提交调用}, {msa_name})
                self.assertTrue(all("7" in 调用.args for 调用 in 提交调用))
                self.assertTrue(all(f"--priority=-{2**31}" in 调用.args for 调用 in 提交调用))
                with patch.object(tasks.subprocess, "run", side_effect=AssertionError("MSA前不得提交GPU")):
                    状态 = pipeline.read_state(self.common.SEQ_202)
                self.assertEqual(状态["gpu_pending"][0]["json_path"], str(inputs[0]))  # 首次登记只创建请求，不能立即放行
                with patch.object(tasks.subprocess, "run", side_effect=AssertionError("MSA前不得提交GPU")):
                    self.assertEqual(pipeline.advance_pending(set(names)), [])
                    msa_jobs[:] = [{"id": 500, "name": "unrelated", "task_stats": {"finished": 1}}]
                    self.assertEqual(pipeline.advance_pending(set(names)), [])
                    self.assertEqual(pipeline.waiting_for_msa(set(names)), set(names))
                self.assertEqual(pipeline.read_state(self.common.SEQ_202)["msa_name"], msa_name)
            with patch.object(pipeline.cache, "load", return_value={"unpairedMsa": "x", "pairedMsa": "x", "templates": []}), \
                    patch.object(pipeline, "hq", return_value=msa_jobs), \
                    patch.object(tasks, "gen_task", return_value=str(root)), \
                    patch.object(tasks.subprocess, "run") as 提交:
                提交.return_value = Mock(returncode=0, stdout="ID=501", stderr="")
                self.assertEqual(pipeline.advance_pending(set(names)), names)
                self.assertEqual(len(提交.call_args_list), 2)
                self.assertTrue(all(调用.args[0][调用.args[0].index("--cpus") + 1] == "1" for 调用 in 提交.call_args_list))
            with patch.object(pipeline.cache, "load", return_value=None), \
                    patch.object(pipeline, "hq", return_value=[{"id": 700, "name": msa_name, "task_stats": {"failed": 1}}]):
                状态 = pipeline.read_state(self.common.SEQ_202)
                状态.pop("submitted_names", None)
                pipeline.write_state(self.common.SEQ_202, 状态)
                with self.assertRaisesRegex(RuntimeError, f"MSA 任务 {msa_name} 未成功"):
                    pipeline.advance_pending()

    def test_MSA内部四个数据库搜索分摊预约CPU(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"PEPOPT_MSA_CACHE": directory}):
            def 模拟数据管线(*args, **kwargs):
                数据 = Path(directory) / "out" / "peptide_msa" / "peptide_msa_data.json"
                数据.parent.mkdir(parents=True)
                数据.write_text(json.dumps({"sequences": [{"protein": {"sequence": "ACDEFGHIK", "unpairedMsa": "A", "pairedMsa": "A", "templates": []}}]}))
                return Mock(returncode=0)
            with patch.object(pipeline.subprocess, "run", side_effect=模拟数据管线) as 运行:
                pipeline.prepare("ACDEFGHIK", Path(directory), 7)
        命令 = 运行.call_args.args[0]
        self.assertIn("--jackhmmer_n_cpu=1", 命令)
        self.assertIn("--nhmmer_n_cpu=1", 命令)
        self.assertIn("--norun_inference", 命令)
        self.assertEqual(运行.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")

    def test_MSA水位包含排队序列且仅运行完成释放(self):
        self.node.load_hq_adapter()
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}), \
                patch("小肽数据库.load_sequence_registry", return_value={}), \
                patch("小肽数据库.load_database", return_value={}), \
                patch("小肽优化_无限.attempted_vars", return_value=set()), \
                patch.object(pipeline, "hq", side_effect=lambda *args, **kwargs: [{"id": 1, "ended": None, "configuration": {"hostname": "node1"}}] if args[:2] == ("worker", "list") else []):
            序列 = self.common.FIXED_A + "ACD"
            输入 = Path(directory) / "input.json"
            输入.write_text(json.dumps({"name": "acd_htr1a", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": 序列}}]}), encoding="utf-8")
            名称 = "acd_htr1a"
            pipeline.write_state(序列, {"sequence": 序列, "msa_name": pipeline._msa_name(序列), "gpu_pending": [{"name": 名称, "json_path": str(输入)}], "submitted_names": [名称]})
            for 状态, 允许补入 in (("waiting", False), ("running", True), ("finished", True)):
                with self.subTest(状态=状态), patch.object(pipeline, "needed", return_value=False), patch.object(pipeline, "bind_prefetch_gpu", side_effect=AssertionError("已有请求不得再次登记")), patch.object(pipeline, "submit_msa") as 提交:
                    作业 = [{"id": 10, "name": 名称, "task_stats": {状态: 1}}]
                    选择器 = Mock(return_value=[])
                    结果 = pipeline.ensure_prefetch(jobs=作业, picker=选择器)
                    提交.assert_not_called()
                    if 允许补入:
                        选择器.assert_called_once_with(2)
                        self.assertIsNone(结果)
                    else:
                        选择器.assert_called_once_with(1)
                        self.assertEqual(结果["sequence"], 序列)
                    self.assertEqual(pipeline.read_state(序列)["submitted_names"], [名称])
            第二序列 = self.common.FIXED_A + "EFG"
            第二输入 = Path(directory) / "second.json"
            第二输入.write_text(json.dumps({"name": "efg_htr1a", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": 第二序列}}]}), encoding="utf-8")
            pipeline.write_state(第二序列, {"sequence": 第二序列, "msa_name": pipeline._msa_name(第二序列), "gpu_pending": [{"name": "efg_htr1a", "json_path": str(第二输入)}], "submitted_names": ["efg_htr1a"]})
            with patch.object(pipeline, "needed", return_value=False), patch.object(pipeline, "submit_msa") as 提交:
                结果 = pipeline.ensure_prefetch(jobs=[{"id": 10, "name": 名称, "task_stats": {"waiting": 1}}, {"id": 11, "name": "efg_htr1a", "task_stats": {"waiting": 1}}], picker=Mock(side_effect=AssertionError("两条等待序列已占满水位")))
                提交.assert_not_called()
                self.assertEqual(结果["sequence"], 序列)
            双请求 = [{"name": 名称, "json_path": str(输入)}, {"name": "acd_asic1a", "json_path": str(输入)}]
            pipeline.write_state(序列, {"sequence": 序列, "msa_name": pipeline._msa_name(序列), "gpu_pending": 双请求, "submitted_names": [名称, "acd_asic1a"]})
            with patch.object(pipeline, "needed", return_value=False), patch.object(pipeline, "submit_msa") as 提交:
                结果 = pipeline.ensure_prefetch(jobs=[{"id": 10, "name": 名称, "task_stats": {"running": 1}}, {"id": 11, "name": "acd_asic1a", "task_stats": {"waiting": 1}}], picker=Mock(side_effect=AssertionError("另一靶标仍等待，序列不能退出水位")))
                提交.assert_not_called()
                self.assertEqual(结果["sequence"], 序列)

    def test_MSA至少预约四核防超订(self):
        self.node.load_hq_adapter()
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            with patch.object(pipeline.cache, "load", return_value=None), \
                    patch.object(pipeline, "msa_cpu_count", return_value=1), \
                    patch.object(pipeline, "hq", side_effect=[[], "600"]) as 提交:
                self.assertEqual(pipeline.submit_msa(self.common.SEQ_202, directory, 0), pipeline._msa_name(self.common.SEQ_202))
            参数 = 提交.call_args.args
            self.assertEqual(参数[参数.index("--cpus") + 1], "4")

    def test_陈旧MSA号不得盲信须核实或重提(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            seq = self.common.SEQ_202
            name = pipeline._msa_name(seq)
            pipeline.write_state(seq, {"sequence": seq, "msa_name": 208})  # 模拟旧状态的过期编号
            with patch.object(pipeline.cache, "load", return_value=None), \
                    patch.object(pipeline, "msa_cpu_count", return_value=4), \
                    patch.object(pipeline, "hq", side_effect=lambda *参数, **kwargs: [] if 参数[:2] == ("job", "list") else "600"):
                self.assertEqual(pipeline.submit_msa(seq, directory, 0), name)
            self.assertEqual(pipeline.read_state(seq)["msa_name"], name)
            # 当前队列存在同名任务 → 复用，不再提交
            with patch.object(pipeline.cache, "load", return_value=None), \
                    patch.object(pipeline, "名字到任务", return_value={name: {"id": 601, "name": name, "task_stats": {"waiting": 1}}}), \
                    patch.object(pipeline, "hq", return_value=[{"info": {"id": 601, "task_stats": {"waiting": 1}}, "submits": [{"array": {"priority": -(2**31)}}]}]) as 提交:
                self.assertEqual(pipeline.submit_msa(seq, directory, 0), name)
                self.assertFalse(any(调用.args and 调用.args[0] == "submit" for 调用 in 提交.call_args_list))

    def test_复用旧等待MSA时降级为最低档(self):
        self.node.load_hq_adapter()
        import MSA预处理 as pipeline

        seq = self.common.SEQ_202
        name = pipeline._msa_name(seq)
        details = [{"info": {"id": 601, "task_stats": {"waiting": 1}}, "submits": [{"array": {"resources": [{"resources": [{"resource": "cpus", "request": {"Compact": 4000}}]}], "program": {"cwd": "/tmp", "stdout": "/tmp/out", "stderr": "/tmp/err", "args": ["python", "MSA预处理.py", "run", "--sequence", seq]}}}]}]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            pipeline.write_state(seq, {"sequence": seq, "msa_name": name})
            with patch.object(pipeline, "needed", return_value=True), patch.object(pipeline, "hq", side_effect=[details, "602", details, None]) as calls:
                pipeline._降级等待MSA(name, {"id": 601, "task_stats": {"waiting": 1}})
            提交 = next(call.args for call in calls.call_args_list if call.args[0] == "submit")
            self.assertIn(f"--priority=-{2**31}", 提交)
            self.assertEqual(提交[提交.index("--cpus") + 1], "4")
            self.assertEqual(提交[提交.index("--cwd") + 1], "/tmp")
            self.assertEqual(提交[提交.index("--stdout") + 1], "/tmp/out")
            self.assertEqual(提交[提交.index("--stderr") + 1], "/tmp/err")
            self.assertIn(("job", "cancel", "601"), [call.args for call in calls.call_args_list])
            旧详情 = [{"info": {"id": 601, "task_stats": {"waiting": 1}}, "submits": [{"array": {"priority": 1000}}]}]
            最新详情 = [{"info": {"id": 601, "task_stats": {"waiting": 1}}, "submits": [{"array": {"priority": -(2**31)}}]}]
            with patch.object(pipeline, "needed", return_value=True), patch.object(pipeline, "名字到任务", return_value={name: {"id": 601, "task_stats": {"waiting": 1}}}), patch.object(pipeline, "_降级等待MSA") as 降级, patch.object(pipeline, "hq", side_effect=[旧详情, 最新详情]):
                pipeline.submit_msa(seq, directory)
                降级.assert_called_once()
                pipeline.submit_msa(seq, directory)
                self.assertEqual(降级.call_count, 1)

    def test_MSA水位等于运行节点数两倍(self):
        self.node.load_hq_adapter()
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}), \
                patch("小肽数据库.load_sequence_registry", return_value={}), \
                patch("小肽数据库.load_database", return_value={}):
            workers = [{"id": 1, "ended": None, "configuration": {"hostname": "node1"}}, {"id": 2, "ended": None, "configuration": {"hostname": "node2"}}, {"id": 3, "ended": None, "configuration": {"hostname": "node1"}}]
            已提交 = []
            def 提交(sequence, *args):
                已提交.append(sequence)
                pipeline.write_state(sequence, {"sequence": sequence, "msa_name": len(已提交)})
                return len(已提交)
            with patch.object(pipeline, "hq", return_value=workers), patch.object(pipeline, "bind_prefetch_gpu", return_value=True), patch.object(pipeline, "submit_msa", side_effect=提交):
                候选 = [self.common.FIXED_A + "NEWPEPTIDE1", self.common.FIXED_A + "OTHERPEPTIDE2", self.common.FIXED_A + "THIRDPEPTIDE3", self.common.FIXED_A + "FOURTHPEPTIDE4"]
                pipeline.ensure_prefetch(jobs=[], picker=lambda n: 候选[:n])
            self.assertEqual(len(已提交), 4)  # 去重 2 节点 → 水位 2×2=4

    def test_MSA就绪预取必须绑定GPU且空请求不放行(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            root = Path(directory)
            sequence = self.common.SEQ_202
            pipeline.write_state(sequence, {"sequence": sequence, "msa_name": 500})
            with patch.object(pipeline.cache, "load", return_value=None), patch.object(pipeline, "needed", return_value=False):
                def 准备(序列, 靶标, 目录):
                    Path(目录).mkdir(parents=True, exist_ok=True)
                    tag = self.db.resolve_tag(sequence[len(self.common.FIXED_A):])
                    for target in 靶标:
                        path = Path(目录) / f"{tag}_{target.lower()}.json"
                        path.write_text(json.dumps(self.common.create_af3_json(sequence, self.inf.TARGET_SEQS[target], path.stem, **self.inf.target_af3_options(target))))
                    return len(靶标), []
                with patch("小肽优化_节点内.prepare_cycle", side_effect=准备), patch("小肽优化_节点内.build_runner_env", return_value={}):
                    self.assertTrue(pipeline.bind_prefetch_gpu(sequence))
            状态 = pipeline.read_state(sequence)
            self.assertEqual(len(状态["gpu_pending"]), 2)
            self.assertNotIn("submitted_names", 状态)
            状态.pop("gpu_pending")
            pipeline.write_state(sequence, 状态)
            with patch.object(pipeline, "hq", return_value=[{"id": 500, "task_stats": {"finished": 1}}]), patch.object(pipeline, "needed", return_value=False):
                self.assertEqual(pipeline.advance_pending(), [])
                self.assertNotIn("submitted_names", pipeline.read_state(sequence))

    def test_预取GPU优先级与补采缺口同口径(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            sequence = self.common.SEQ_202
            tag = self.db.resolve_tag(sequence[len(self.common.FIXED_A):])
            pipeline.write_state(sequence, {"sequence": sequence, "msa_name": 500})
            def 准备(序列, 靶标, 目录):
                Path(目录).mkdir(parents=True, exist_ok=True)
                for target in 靶标:
                    path = Path(目录) / f"{tag}_{target.lower()}.json"
                    path.write_text(json.dumps(self.common.create_af3_json(sequence, self.inf.TARGET_SEQS[target], path.stem, **self.inf.target_af3_options(target))))
                return len(靶标), []
            with patch.object(pipeline.cache, "load", return_value=None), patch.object(pipeline, "needed", return_value=False), \
                    patch("小肽数据库.load_database", return_value={tag: {"iptm_asic1a": 0.5}}), \
                    patch("小肽数据库.load_sequence_registry", return_value={tag: {"var": sequence[len(self.common.FIXED_A):], "peptide": sequence}}), \
                    patch("小肽优化_节点内.prepare_cycle", side_effect=准备), \
                    patch("小肽优化_节点内.build_runner_env", return_value={}), \
                    patch.object(pipeline, "submit_msa", return_value=None) as 提交MSA:
                self.assertTrue(pipeline.bind_prefetch_gpu(sequence))
            状态 = pipeline.read_state(sequence)
            优先级 = {请求["name"]: 请求["priority"] for 请求 in 状态["gpu_pending"]}
            self.assertEqual(优先级, {f"{tag}_htr1a": self.node.RESAMPLE_PRIORITY + 1})
            self.assertEqual(提交MSA.call_args_list[0].args[2], self.node.RESAMPLE_PRIORITY + 1)

    def test_预取全新探索候选与refill同口径用零优先级(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            sequence = self.common.FIXED_A + "BRANDNEWPEP"
            tag = self.db.resolve_tag("BRANDNEWPEP")
            def 准备(序列, 靶标, 目录):
                Path(目录).mkdir(parents=True, exist_ok=True)
                for target in 靶标:
                    path = Path(目录) / f"{tag}_{target.lower()}.json"
                    path.write_text(json.dumps(self.common.create_af3_json(sequence, self.inf.TARGET_SEQS[target], path.stem, **self.inf.target_af3_options(target))))
                return len(靶标), []
            with patch.object(pipeline.cache, "load", return_value=None), patch.object(pipeline, "needed", return_value=False), \
                    patch("小肽数据库.load_database", return_value={}), \
                    patch("小肽数据库.load_sequence_registry", return_value={}), \
                    patch("小肽优化_节点内.prepare_cycle", side_effect=准备), \
                    patch("小肽优化_节点内.build_runner_env", return_value={}), \
                    patch.object(pipeline, "submit_msa", return_value=None) as 提交MSA:
                self.assertTrue(pipeline.bind_prefetch_gpu(sequence, fresh=True))
            状态 = pipeline.read_state(sequence)
            self.assertEqual({请求["priority"] for 请求 in 状态["gpu_pending"]}, {0})
            self.assertEqual(len(状态["gpu_pending"]), len(self.db.PRODUCT_TARGETS))
            self.assertEqual(提交MSA.call_args_list[0].args[2], 0)

    def test_register_gpu跨目录同名去重取高优先级(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            sequence = self.common.SEQ_202
            tag = self.db.resolve_tag(sequence[len(self.common.FIXED_A):])
            name = f"{tag}_htr1a"
            内容 = json.dumps(self.common.create_af3_json(sequence, self.inf.TARGET_SEQS["HTR1A"], name, **self.inf.target_af3_options("HTR1A")))
            p1 = Path(directory) / "inputs" / f"{name}.json"; p1.parent.mkdir(parents=True); p1.write_text(内容)
            p2 = Path(directory) / "queue_inputs" / f"{name}.json"; p2.parent.mkdir(parents=True); p2.write_text(内容)
            with patch.object(pipeline, "submit_msa", return_value=500):
                pipeline.register_gpu(str(p1), {}, str(Path(directory) / "t"), 0, 1, name)
                pipeline.register_gpu(str(p2), {}, str(Path(directory) / "t"), 24, 1, name)
            pending = pipeline.read_state(sequence)["gpu_pending"]
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["priority"], 24)

    def test_advance_pending同名去重并接管已在队任务(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            sequence = self.common.SEQ_202
            tag = self.db.resolve_tag(sequence[len(self.common.FIXED_A):])
            name = f"{tag}_htr1a"
            内容 = json.dumps(self.common.create_af3_json(sequence, self.inf.TARGET_SEQS["HTR1A"], name, **self.inf.target_af3_options("HTR1A")))
            p1 = Path(directory) / "inputs" / f"{name}.json"; p1.parent.mkdir(parents=True); p1.write_text(内容)
            p2 = Path(directory) / "queue_inputs" / f"{name}.json"; p2.parent.mkdir(parents=True); p2.write_text(内容)
            req1 = {"json_path": str(p1), "env": {}, "task_root": str(Path(directory) / "t"), "priority": 0, "gpus": 1, "name": name}
            req2 = dict(req1, json_path=str(p2), priority=23)
            pipeline.write_state(sequence, {"sequence": sequence, "msa_name": 500, "gpu_pending": [req1, req2]})
            with patch.object(pipeline, "needed", return_value=False), \
                    patch.object(pipeline, "hq", return_value=[{"id": 77, "name": name, "task_stats": {"running": 1}}]), \
                    patch("af3任务.submit") as 提交:
                pipeline.advance_pending()
            提交.assert_not_called()
            状态 = pipeline.read_state(sequence)
            self.assertEqual(状态["submitted_names"], [name])
            self.assertEqual(len(状态["gpu_pending"]), 1)

    def test_advance_pending已有分靶标不重复提交(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            sequence = self.common.SEQ_202
            tag = self.db.resolve_tag(sequence[len(self.common.FIXED_A):])
            name = f"{tag}_htr1a"
            内容 = json.dumps(self.common.create_af3_json(sequence, self.inf.TARGET_SEQS["HTR1A"], name, **self.inf.target_af3_options("HTR1A")))
            p1 = Path(directory) / "inputs" / f"{name}.json"; p1.parent.mkdir(parents=True); p1.write_text(内容)
            req = {"json_path": str(p1), "env": {}, "task_root": str(Path(directory) / "t"), "priority": 23, "gpus": 1, "name": name}
            pipeline.write_state(sequence, {"sequence": sequence, "msa_name": 500, "gpu_pending": [req]})
            with patch.object(pipeline, "needed", return_value=False), \
                    patch.object(pipeline, "hq", return_value=[]), \
                    patch("小肽数据库.load_database", return_value={tag: {"iptm_htr1a": 0.6}}), \
                    patch("af3任务.submit") as 提交:
                pipeline.advance_pending()
            提交.assert_not_called()
            self.assertEqual(pipeline.read_state(sequence)["submitted_names"], [])

    def test_纯等待GPU任务按缺口重提且旧号无缝替换(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            sequence = self.common.SEQ_202
            tag = self.db.resolve_tag(sequence[len(self.common.FIXED_A):])
            等待名 = f"{tag}_htr1a"
            运行名 = f"{self.db.resolve_tag('RUNNINGPEP')}_htr1a"
            等待请求 = {"json_path": f"/tmp/{等待名}.json", "env": {}, "task_root": "/tmp/tasks", "priority": 0, "gpus": 1, "name": 等待名}
            运行请求 = dict(等待请求, name=运行名)
            pipeline.write_state(sequence, {"sequence": sequence, "msa_name": "msa_a", "gpu_pending": [等待请求], "submitted_names": [等待名]})
            pipeline.write_state(self.common.FIXED_A + "RUNNINGPEP", {"sequence": self.common.FIXED_A + "RUNNINGPEP", "msa_name": "msa_b", "gpu_pending": [运行请求], "submitted_names": [运行名]})
            任务表 = {等待名: {"id": 700, "name": 等待名, "task_stats": {"waiting": 1}}, 运行名: {"id": 701, "name": 运行名, "task_stats": {"running": 1}}}
            调用 = []
            def 假hq(*参数, **关键字):
                调用.append(参数)
                return ""
            with patch.object(pipeline, "needed", return_value=False), \
                    patch.object(pipeline, "各靶标优先级", return_value=(tag, {"HTR1A": self.node.RESAMPLE_PRIORITY + 1, "ASIC1A": 0})), \
                    patch.object(pipeline, "名字到任务", side_effect=lambda 名称=None: 任务表 if 名称 is None else {n: 任务表[n] for n in 名称 if n in 任务表}), \
                    patch.object(pipeline, "hq", side_effect=假hq), \
                    patch("af3任务.submit", return_value=等待名) as 提交:
                替换 = pipeline.reprioritize_waiting()
            self.assertEqual(替换, {等待名: 等待名})
            self.assertEqual(提交.call_count, 1)
            self.assertEqual(提交.call_args.kwargs["priority"], self.node.RESAMPLE_PRIORITY + 1)
            self.assertIn(("job", "cancel", "700"), 调用)
            self.assertNotIn(("job", "cancel", "701"), 调用)
            状态 = pipeline.read_state(sequence)
            self.assertEqual(状态["submitted_names"], [等待名])  # 名称不变，不保存编号替换链
            self.assertNotIn("name_replaced", 状态)
            self.assertEqual(状态["gpu_pending"][0]["priority"], self.node.RESAMPLE_PRIORITY + 1)
            self.assertEqual(pipeline.read_state(self.common.FIXED_A + "RUNNINGPEP")["submitted_names"], [运行名])

    def test_重复任务号去重查询且只重提一次(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            sequence = self.common.SEQ_202
            tag = self.db.resolve_tag(sequence[len(self.common.FIXED_A):])
            名称 = f"{tag}_htr1a"
            请求 = {"json_path": f"/tmp/{名称}.json", "env": {}, "task_root": "/tmp/tasks", "priority": 0, "gpus": 1, "name": 名称}
            pipeline.write_state(sequence, {"sequence": sequence, "msa_name": "msa_a", "gpu_pending": [dict(请求)], "submitted_names": [名称]})
            调用 = []
            def 假hq(*参数, **关键字):
                调用.append(参数)
                return ""
            with patch.object(pipeline, "needed", return_value=False), \
                    patch.object(pipeline, "各靶标优先级", return_value=(tag, {"HTR1A": self.node.RESAMPLE_PRIORITY + 1, "ASIC1A": 0})), \
                    patch.object(pipeline, "名字到任务", return_value={名称: {"id": 700, "name": 名称, "task_stats": {"waiting": 1}}}), \
                    patch.object(pipeline, "hq", side_effect=假hq), \
                    patch("af3任务.submit", return_value=名称) as 提交:
                替换 = pipeline.reprioritize_waiting()
            self.assertEqual(替换, {名称: 名称})
            self.assertEqual(提交.call_count, 1)
            self.assertEqual(调用.count(("job", "cancel", "700")), 1)
            self.assertEqual(pipeline.read_state(sequence)["gpu_pending"][0]["priority"], self.node.RESAMPLE_PRIORITY + 1)

    def test_HQ日志重置后丢失任务重新放行且已有分不重算(self):
        self.node.load_hq_adapter()
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            sequence = self.common.SEQ_202
            tag = self.db.resolve_tag(sequence[len(self.common.FIXED_A):])
            htr_path = Path(directory) / f"{tag}_htr1a.json"
            htr_path.write_text("{}")
            htr = {"json_path": str(htr_path), "env": {}, "task_root": "/tmp/t", "priority": 0, "gpus": 1, "name": f"{tag}_htr1a"}
            asic = dict(htr, name=f"{tag}_asic1a")
            失效 = dict(htr, json_path=str(Path(directory) / "已清理.json"), name=f"{tag}_htr1a_s9")
            补采 = dict(htr, priority=21, name=f"{tag}_asic1a_s42")
            在途 = dict(htr, priority=24, name=f"{tag}_asic1a_s43")
            requests = [htr, asic, 失效, 补采, 在途]
            pipeline.write_state(sequence, {"sequence": sequence, "msa_name": pipeline._msa_name(sequence),
                                            "gpu_pending": requests, "submitted_names": [request["name"] for request in requests]})
            jobs = [{"id": 2, "name": 在途["name"], "task_stats": {"running": 1}}]
            with patch.object(pipeline, "hq", return_value=jobs) as 查询, \
                    patch.object(pipeline, "needed", return_value=False), \
                    patch("小肽数据库.load_database", return_value={tag: {"iptm_asic1a": 0.5}}), \
                    patch("小肽数据库.load_sequence_registry", return_value={tag: {"var": sequence[len(self.common.FIXED_A):], "peptide": sequence}}), \
                    patch("小肽数据库.find_summary", return_value=False), \
                    patch("af3任务.submit") as 提交:
                pipeline.advance_pending()
            查询.assert_called_once_with("job", "list", "--all")
            self.assertEqual([调用.kwargs["name"] for 调用 in 提交.call_args_list], [htr["name"], 补采["name"]])
            状态 = pipeline.read_state(sequence)
            self.assertEqual(状态["submitted_names"], [在途["name"], htr["name"], 补采["name"]])
            self.assertEqual({request["name"]: request["priority"] for request in 状态["gpu_pending"]},
                             {htr["name"]: self.node.RESAMPLE_PRIORITY + 1, 补采["name"]: 21, 在途["name"]: 24})

    def test_离线重建MSA状态保留待算种子(self):
        self.node.load_hq_adapter()
        import MSA预处理 as pipeline

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            root = Path(directory)
            sequence = self.common.SEQ_202
            tag = self.db.resolve_tag(self.common.ORIG_TAIL)
            base_name = f"{tag}_htr1a"
            seed_name = f"{base_name}_s42"
            seed_path = root / "renamed.json"
            seed_path.write_text(json.dumps({"name": seed_name, "modelSeeds": [42],
                                            "sequences": [{"protein": {"id": "A", "sequence": sequence}}]}),
                                 encoding="utf-8")
            base = {"name": base_name, "json_path": str(root / "base.json"), "priority": 20}
            run_env = {"AF3_OUT_DIR": str(root / "results"), "PEPOPT_MSA_CACHE": str(root / "cache")}
            seed = dict(base, name=seed_name, json_path=str(seed_path), priority=29, task_root=str(root / "old_tasks"), env=dict(run_env, SLURM_JOB_ID="42", TASKCTL_HQ="/tmp/old-hq"))
            absent = dict(base, name=f"{base_name}_s43")
            冻结名 = f"{base_name}_s44"
            冻结副本 = Path(seed["task_root"]) / 冻结名 / f"{冻结名}.json"
            冻结副本.parent.mkdir(parents=True)
            冻结数据 = json.loads(seed_path.read_text(encoding="utf-8"))
            冻结副本.write_text(json.dumps(dict(冻结数据, name=冻结名, modelSeeds=[44])), encoding="utf-8")
            待恢复 = dict(seed, name=冻结名, json_path=str(root / "removed.json"))
            old = {"sequence": sequence, "msa_job": 42, "gpu_ids": [1, 2],
                   "gpu_pending": [base, seed, dict(seed, priority=25), absent, 待恢复]}
            pipeline.write_state(sequence, old)
            source_file = pipeline.state_path(sequence)
            destination = root / "staged"
            安装目录 = root / "installed"
            with patch.object(self.db, "load_database", return_value={tag: {"iptm_htr1a": 0.6}}), \
                    patch.object(pipeline, "hq", side_effect=AssertionError("离线转换不访问 HQ")):
                counts = pipeline.rebuild_state(source_file.parent, destination, installed_root=安装目录)
                with self.assertRaises(FileExistsError):
                    pipeline.rebuild_state(source_file.parent, destination)
            destination.rename(安装目录)
            migrated = json.loads((安装目录 / source_file.name).read_text(encoding="utf-8"))
            migrated_input = 安装目录 / "inputs" / f"{seed_name}.json"
            self.assertEqual(migrated_input.read_bytes(), seed_path.read_bytes())
            迁移副本 = 安装目录 / "inputs" / f"{冻结名}.json"
            self.assertEqual(迁移副本.read_bytes(), 冻结副本.read_bytes())
            seed_path.unlink()
            self.assertTrue(migrated_input.is_file())
            expected = dict(seed, json_path=str(migrated_input), task_root=str(安装目录 / "gpu_tasks"), env=run_env)
            self.assertEqual(migrated, {"sequence": sequence, "msa_name": pipeline._msa_name(sequence), "gpu_pending": [expected, dict(expected, name=冻结名, json_path=str(迁移副本))], "submitted_names": []})
            self.assertEqual(counts, dict(states=1, requests=2, completed=1, inactive=0, missing_inputs=1, missing_seed_inputs=1, recovered_inputs=1))
            self.assertEqual(pipeline.read_state(sequence), old)

    def test_MSA状态和HQ使用同一中间层目录(self):
        self.node.load_hq_adapter()
        import MSA预处理 as pipeline

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_HOME": directory, "PEPOPT_DB_ROOT": str(Path(directory) / "other")}, clear=True):
            root = Path(directory) / "运行状态"
            self.assertEqual(pipeline._state_root(), root / "msa_pipeline")
            with patch.object(pipeline.subprocess, "run", return_value=Mock(returncode=0, stdout="[]")) as query:
                self.assertEqual(pipeline.hq("job", "list", "--all"), [])
            self.assertEqual(query.call_args.kwargs["env"]["HQ_SERVER_DIR"], str(root / "server"))

    def test_MSA丢失保留名称和请求且不直接重提(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            states = {}
            for index in range(5):
                seq = self.common.FIXED_A + f"DORMANT{index}"
                states[seq] = {"sequence": seq, "msa_name": pipeline._msa_name(seq), "gpu_pending": [{"name": f"s{index}_htr1a"}]}
                pipeline.write_state(seq, states[seq])
            with patch.object(pipeline.cache, "load", return_value=None), \
                    patch.object(pipeline, "hq", return_value=[]), \
                    patch.object(pipeline, "submit_msa") as 提交:
                self.assertEqual(pipeline.advance_pending(), [])
            提交.assert_not_called()
            for seq, state in states.items():
                self.assertEqual(pipeline.read_state(seq), state)

    def test_休眠MSA按节点水位逐条恢复(self):
        self.node.load_hq_adapter()
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory, "PEPOPT_TARGET_CONFIG": str(self.测试配置)}):
            jobs = []
            for index in range(5):
                seq = self.common.FIXED_A + f"DORMANT{index}"
                path = (Path(directory) / f"input-{index}.json").resolve()
                path.write_text("{}", encoding="utf-8")
                old_name = f"s{index}_htr1a_s2"
                request = {"json_path": str(path), "priority": 118, "name": f"s{index}_htr1a_s3"}
                pipeline.write_state(seq, {"sequence": seq, "msa_name": pipeline._msa_name(seq),
                                            "gpu_pending": [dict(request, name=old_name, priority=999), request],
                                            "submitted_names": [old_name]})
                jobs.append({"id": index + 1, "name": old_name, "task_stats": {"finished": 1}})
            workers = [{"id": 1, "ended": None, "configuration": {"hostname": "node1"}}, {"id": 2, "ended": None, "configuration": {"hostname": "node2"}}]
            已提交 = []
            def 提交(seq, task_root, priority):
                已提交.append((seq, priority))
                return pipeline._msa_name(seq)
            with patch.object(pipeline.cache, "load", return_value=None), \
                    patch.object(pipeline, "hq", side_effect=lambda *args, **kwargs: workers if args[:2] == ("worker", "list") else []), \
                    patch.object(pipeline, "submit_msa", side_effect=提交), \
                    patch("小肽数据库.load_sequence_registry", return_value={}), \
                    patch("小肽数据库.load_database", return_value={}), \
                    patch("小肽优化_无限.attempted_vars", return_value=set()):
                pipeline.ensure_prefetch(jobs=jobs, picker=lambda count: [])
            self.assertEqual(len(已提交), 0)  # 5 条状态已占满 4 个水位，不再重复提交

    def test_已提交GPU任务的序列不再占预取水位(self):
        self.node.load_hq_adapter()
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            已提交序列 = self.common.FIXED_A + "DONETARGET1"
            在跑序列 = self.common.FIXED_A + "RUNTARGET2"
            pipeline.write_state(已提交序列, {"sequence": 已提交序列, "msa_name": pipeline._msa_name(已提交序列), "gpu_pending": [{"json_path": "/tmp/a.json", "env": {}, "task_root": "/tmp/t", "priority": 23, "gpus": 1, "name": "sd1_htr1a"}]})
            pipeline.write_state(在跑序列, {"sequence": 在跑序列, "msa_name": pipeline._msa_name(在跑序列), "gpu_pending": [{"json_path": "/tmp/b.json", "env": {}, "task_root": "/tmp/t", "priority": 23, "gpus": 1, "name": "sr2_htr1a"}]})
            workers = [{"id": 1, "ended": None, "configuration": {"hostname": "node1"}}, {"id": 2, "ended": None, "configuration": {"hostname": "node2"}}]
            jobs = [{"id": 5, "name": "sd1_htr1a", "task_stats": {"finished": 1}}, {"id": 6, "name": "sr2_htr1a", "task_stats": {"running": 1}}]
            def 假hq(*参数, **关键字):
                return workers if 参数[0] == "worker" else []
            提交 = []
            def 假提交(seq, *args):
                提交.append(seq)
                return pipeline._msa_name(seq)
            with patch.object(pipeline.cache, "load", return_value=None), \
                    patch.object(pipeline, "hq", side_effect=假hq), \
                    patch.object(pipeline, "submit_msa", side_effect=假提交), \
                    patch("小肽数据库.load_sequence_registry", return_value={}), \
                    patch("小肽数据库.load_database", return_value={}), \
                    patch("小肽优化_无限.attempted_vars", return_value=set()), \
                    patch("os.path.isfile", return_value=True):
                picker = Mock(return_value=[])
                pipeline.ensure_prefetch(jobs=jobs, picker=picker)
            self.assertEqual(提交, [])
            picker.assert_called_once_with(4)

    def test_MSA旧号撞新任务按名字识别不误认(self):
        import MSA预处理 as pipeline
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            seq = self.common.SEQ_202
            name = pipeline._msa_name(seq)
            pipeline.write_state(seq, {"sequence": seq, "msa_name": name, "gpu_pending": [{"json_path": "/tmp/x.json", "env": {}, "task_root": "/tmp/t", "priority": 118, "gpus": 1, "name": "s_htr1a"}]})
            撞号 = [{"id": 3, "name": "unrelated", "task_stats": {"running": 1}}]
            def 假hq(*参数, **关键字):
                if 参数[:2] == ("job", "list"):
                    return 撞号
                self.assertEqual(参数, ("worker", "list"))
                return [{"id": 1, "ended": None, "configuration": {"hostname": "node1"}}]
            with patch.object(pipeline.cache, "load", return_value=None), \
                    patch.object(pipeline, "hq", side_effect=假hq), \
                    patch.object(pipeline, "submit_msa", return_value=name) as 提交, \
                    patch("小肽数据库.load_sequence_registry", return_value={}), \
                    patch("小肽数据库.load_database", return_value={}), \
                    patch("os.path.isfile", return_value=True):
                self.assertEqual(pipeline.advance_pending({"s_htr1a"}), [])
                提交.assert_not_called()
                pipeline.ensure_prefetch(jobs=撞号, picker=lambda count: [])
            提交.assert_called_once_with(seq, str(pipeline._state_root()).replace(str(pipeline._state_root()), str(Path(directory) / "msa_pipeline")), 118)
            self.assertEqual(pipeline.read_state(seq)["msa_name"], name)

    def test_已有长驻排队仍会调用逐档补齐入口(self):
        with patch.object(self.loc, "PREFLIGHT_OK", True), patch.object(self.loc, "loop_job_active", return_value=["old-large"]), patch.object(self.loc, "逐档启动循环", return_value={"plan": [{"gpu_memory": 40}]}) as 启动:
            self.assertEqual(self.loc.submit_loop_job(list(self.db.PRODUCT_TARGETS), 8), {"plan": [{"gpu_memory": 40}]})
            启动.assert_called_once_with(list(self.db.PRODUCT_TARGETS), 8, None)

    def test_启动已在线时不重建离线需求(self):
        with patch.object(self.loc.subprocess, "run", return_value=Mock(returncode=0)), patch.object(self.node, "drain_backlog") as 全量补齐:
            self.assertEqual(self.loc.逐档启动循环(list(self.db.PRODUCT_TARGETS), 8), {"主服务在线": True, "plan": []})
            全量补齐.assert_not_called()

    def test_离线启动没有旧JSON时仍准备下一批搜索(self):
        捕获 = {}

        def 假执行(命令, **kwargs):
            if 命令[-2:] == ["server", "info"]:
                return Mock(returncode=1)
            if 命令[0] == "squeue":
                return Mock(stdout="")
            raise AssertionError(命令)

        def 准备(序列, 靶标, 目录):
            捕获["序列"] = list(序列)
            for 靶 in 靶标:
                路径 = Path(目录) / f"snew_{靶.lower()}.json"
                路径.write_text(json.dumps(self.common.create_af3_json(
                    序列[0], self.inf.TARGET_SEQS[靶], 路径.stem,
                    **self.inf.target_af3_options(靶))), encoding="utf-8")
            return len(靶标), []

        class 假控制器:
            def __init__(self, **kwargs):
                pass

            def tick(self, apply):
                捕获["请求"] = json.loads((Path(os.environ["TASKCTL_STATE"]) / "逐档启动.json").read_text())["请求"]
                return {"plan": [{"gpu_memory": 80}]}

        class 假加载器:
            def create_module(self, spec):
                return None

            def exec_module(self, module):
                module.Controller = 假控制器

        class 假规范:
            def __init__(self, name, path):
                self.name = name
                self.origin = str(path)
                self.loader = 假加载器()
                self.submodule_search_locations = None
                self.has_location = False

        原规范 = importlib.util.spec_from_file_location

        def 构造规范(name, path):
            if name == "逐档扩容入口":
                return 假规范(name, path)
            return 原规范(name, path)

        with tempfile.TemporaryDirectory() as 临时库, \
                patch.object(self.db, "db_root", return_value=临时库), \
                patch.object(self.loc.subprocess, "run", side_effect=假执行), \
                patch.object(self.db, "load_sequence_registry", return_value={}), \
                patch.object(self.db, "load_database", return_value={}), \
                patch.object(self.db, "find_summary", side_effect=lambda 路径: "已完成" if "sold_htr1a" in str(路径) else None), \
                patch.object(self.inf, "sweep_pick", return_value=[self.common.SEQ_202]) as 取批, \
                patch.object(self.node, "prepare_cycle", side_effect=准备), \
                patch.object(self.loc, "build_loop_job_cmd", return_value=(["sbatch", "--export=ALL,PEPOPT_CYCLE_SEQS=2"], "118.0")), \
                patch("importlib.util.spec_from_file_location", side_effect=构造规范):
            旧输入 = Path(临时库) / "queue_inputs"
            旧输入.mkdir()
            旧输入.joinpath("sold_htr1a.json").write_text("{}", encoding="utf-8")
            self.assertEqual(self.loc.逐档启动循环(list(self.db.PRODUCT_TARGETS), 2), {"plan": [{"gpu_memory": 80}]})
        取批.assert_called_once_with(list(self.db.PRODUCT_TARGETS), 2)
        self.assertEqual(捕获["序列"], [self.common.SEQ_202])
        self.assertEqual(len(捕获["请求"]), 2)

    def test_af3_memory_estimate_tracks_size_not_gpu_models(self):
        spec = importlib.util.spec_from_file_location("af3_memory", ROOT / "af3适配" / "af3任务.py")
        tasks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tasks)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"

            def estimate(length, copies=1, **settings):
                path.write_text(json.dumps(self.common.create_af3_json(
                    self.common.SEQ_202, "A" * length, "memory-test",
                    target_copies=copies)))
                return tasks.minimum_gpu_memory(str(path), settings)

            self.assertEqual(estimate(422), estimate(423))
            self.assertLess(estimate(422), estimate(593))
            self.assertLess(estimate(526), estimate(526, copies=3))
            self.assertEqual(estimate(526, copies=3), estimate(526 * 3))
            self.assertEqual(estimate(593, PEPOPT_GPU_TYPE="V100-32GB"),
                             estimate(593, PEPOPT_GPU_TYPE="A100-80GB"))
            self.assertEqual(estimate(593, AF3_MEMORY_FIXED_GB="2",
                                      AF3_MEMORY_PAIR_GB="4",
                                      AF3_MEMORY_MARGIN="1.25"), 6)
            self.assertGreater(estimate(6000), estimate(5000))
            for setting, value in (("AF3_MEMORY_FIXED_GB", "-1"),
                                   ("AF3_MEMORY_PAIR_GB", "nan"),
                                   ("AF3_MEMORY_MARGIN", "0.5")):
                with self.subTest(setting=setting), self.assertRaises(ValueError):
                    estimate(593, **{setting: value})
            path.write_text(json.dumps({"sequences": [
                {"protein": {"id": "A", "sequence": "AAA"}},
                {"ligand": {"id": "B", "ccdCodes": ["ATP"]}},
            ]}))
            with self.assertRaisesRegex(ValueError, "仅支持蛋白体系"):
                tasks.minimum_gpu_memory(str(path))

    def test_queue_refill_keeps_each_target_waiting_without_duplicates(self):
        spec = importlib.util.spec_from_file_location("af3_queue", ROOT / "af3适配" / "af3任务.py")
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"PEPOPT_DB_ROOT": str(root / "db")}):
                self.db.paths(ensure=True)
                for tag, variable, score in (("s000", "SPVDAVCS", 0.1),
                                              ("s999", "SPVDVVAS", 0.8)):
                    peptide = self.common.FIXED_A + variable
                    self.db.register_sequence(tag, variable, peptide)
                    for target in ("HTR1A", "BIN1"):
                        self.db.upsert_result(tag, target, score,
                                              peptide=peptide, var=variable)
                waiting = [
                    {"id": 1, "name": "s000_bin1", "task_stats": {"waiting": 1}},
                    {"id": 2, "name": "s999_asic1a", "task_stats": {"running": 1}},
                ]
                submitted = []

                def submit(path, env, task_root, priority=0):
                    job = json.loads(Path(path).read_text())
                    submitted.append(job)
                    waiting.append({"id": len(waiting) + 1, "name": job["name"],
                                    "task_stats": {"waiting": 1}})
                    return waiting[-1]["id"]

                adapter.submit = Mock(side_effect=submit)
                new_peptide = self.common.FIXED_A + "SPVDVVCA"
                with patch.object(self.inf, "sweep_pick", return_value=[new_peptide]) as pick:
                    refiller = self.node.HqQueueRefiller(
                        self.db.PRODUCT_TARGETS, time.time() + 86400, adapter)
                    refiller.refill(waiting)
                    names = {job["name"] for job in submitted}
                    self.assertIn("s000_asic1a", names)
                    self.assertNotIn("s999_asic1a", names)
                    self.assertFalse(any(name.endswith(("_bin1", "_unc13c")) for name in names))
                    self.assertEqual(adapter.waiting_target_counts(waiting, self.db.PRODUCT_TARGETS),
                                     dict.fromkeys(self.db.PRODUCT_TARGETS, 1))
                    for call in adapter.submit.call_args_list:
                        name = Path(call.args[0]).stem
                        self.assertEqual(call.kwargs["priority"],
                                         self.node.RESAMPLE_PRIORITY + 2
                                         if name == "s000_asic1a" else 0)
                    self.assertEqual(pick.call_count, 1)
                    previous = adapter.submit.call_count
                    refiller.refill(waiting)
                    self.assertEqual(adapter.submit.call_count, previous)
                    self.assertEqual(pick.call_count, 1)
                    refiller.deadline = 0
                    refiller.refill([])
                    self.assertEqual(adapter.submit.call_count, previous)

    def test_账本重置丢失任务按名接管或重提而非崩溃(self):
        适配器 = self.node.load_hq_adapter()
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "copied-base.json").write_text(json.dumps({"name": "s000_asic1a", "modelSeeds": [1]}))
            (bundle / "copied-resample.json").write_text(json.dumps({"name": "s000_htr1a_s42", "modelSeeds": [42]}))
            初始队列 = [{"id": 7, "name": "s000_asic1a", "task_stats": {"running": 1}},
                        {"id": 8, "name": "s000_htr1a_s42", "task_stats": {"waiting": 1}}]
            重置后队列 = [{"id": 3, "name": "s000_asic1a", "task_stats": {"running": 1}}]
            提交记录 = []
            def 假提交(path, env, task_root, priority=0, **kwargs):
                提交记录.append(kwargs["name"])
                self.assertEqual(kwargs["name"], 适配器.prediction_name(path))
                return kwargs["name"]
            with patch.object(self.node, "load_hq_adapter", return_value=适配器), \
                    patch.object(适配器, "queue_jobs", side_effect=[初始队列, 重置后队列]), \
                    patch.object(适配器, "submit", side_effect=假提交), \
                    patch.object(适配器, "wait", side_effect=[适配器.任务丢失(["s000_asic1a", "s000_htr1a_s42"]), None]) as 等待, \
                    patch.object(self.db, "find_summary", return_value=False), \
                    patch.object(self.node, "_HQ_REFILL", None), \
                    patch.object(self.node, "build_runner_env", return_value={}):
                self.assertEqual(self.node.run_af3_cycle_hq(str(bundle)), 0)
            self.assertEqual(提交记录, ["s000_htr1a_s42"])  # 普通预测按名接管，补采种子按名重提
            self.assertEqual(等待.call_args_list[1].args[0], ["s000_asic1a", "s000_htr1a_s42"])

    def test_账本重置且结果已在盘上则不重提(self):
        适配器 = self.node.load_hq_adapter()
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "copied-base.json").write_text(json.dumps({"name": "s000_asic1a", "modelSeeds": [1]}))
            队列 = [{"id": 7, "name": "s000_asic1a", "task_stats": {"running": 1}}]
            with patch.object(self.node, "load_hq_adapter", return_value=适配器), \
                    patch.object(适配器, "queue_jobs", side_effect=[队列, []]), \
                    patch.object(适配器, "submit") as 提交, \
                    patch.object(适配器, "wait", side_effect=[适配器.任务丢失(["s000_asic1a"]), None]), \
                    patch.object(self.db, "find_summary", return_value=True), \
                    patch.object(self.node, "_HQ_REFILL", None), \
                    patch.object(self.node, "build_runner_env", return_value={}):
                self.assertEqual(self.node.run_af3_cycle_hq(str(bundle)), 0)
            提交.assert_not_called()

    def test_HQ事件仅在任务或worker状态变化时刷新队列(self):
        适配器 = self.node.load_hq_adapter()
        for 类型 in ("task-started", "task-finished", "task-failed", "task-canceled", "task-aborted", "worker-connected", "worker-lost", "server-stop"):
            self.assertTrue(适配器.需要刷新队列({"event": {"type": 类型}}))
        for 类型 in ("job-created", "job-completed", "worker-overview"):
            self.assertFalse(适配器.需要刷新队列({"event": {"type": 类型}}))
        with self.assertRaisesRegex(ValueError, "事件内容无效"):
            适配器.需要刷新队列({"event": None})

    def test_HQ完成事件触发回调且不定时轮询(self):
        spec = importlib.util.spec_from_file_location("af3_wait", ROOT / "af3适配" / "af3任务.py")
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        callback = Mock()
        running = [{"id": 7, "name": "s000_htr1a", "task_stats": {"running": 1}}]
        finished = [{"id": 7, "name": "s000_htr1a", "task_stats": {"finished": 1}}]
        with patch.object(adapter, "queue_jobs", side_effect=[running, finished]), \
                patch.object(adapter, "任务事件流", return_value=iter([{"event": {"type": "task-finished", "job": 7, "task": 0}}])), \
                patch("MSA预处理.ensure_prefetch", return_value=None), \
                patch("MSA预处理.advance_pending"), \
                patch.object(adapter.time, "sleep") as sleep:
            adapter.wait(["s000_htr1a"], on_poll=callback, poll_seconds=1)
            self.assertEqual(callback.call_count, 2)
            sleep.assert_not_called()

    def test_GPU名称在MSA完成前可以等待(self):
        adapter = self.node.load_hq_adapter()
        import MSA预处理 as pipeline

        sequence = "ACDEFGHIK"
        previous_name = "sample_target_s1"
        gpu_name = "sample_target_s2"
        msa_name = pipeline._msa_name(sequence)
        jobs = [{"id": 7, "name": msa_name, "task_stats": {"running": 1}},
            {"id": 6, "name": previous_name, "task_stats": {"finished": 1}}]
        cached = None

        def events():
            nonlocal cached
            cached = {"unpairedMsa": "x", "pairedMsa": "x", "templates": []}
            jobs[0]["task_stats"] = {"finished": 1}
            yield {"event": {"type": "task-finished", "job": 7}}
            self.assertEqual(jobs[-1]["name"], gpu_name)
            jobs[-1]["task_stats"] = {"finished": 1}
            yield {"event": {"type": "task-finished", "job": 8}}

        def submit_gpu(*args, **kwargs):
            self.assertEqual(kwargs["name"], gpu_name)
            jobs.append({"id": 8, "name": gpu_name, "task_stats": {"waiting": 1}})
            return gpu_name

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TASKCTL_STATE": directory}):
            path = Path(directory) / "input.json"
            path.write_text("{}", encoding="utf-8")
            request = {"name": gpu_name, "json_path": str(path), "env": {}, "task_root": directory, "priority": 0}
            pipeline.write_state(sequence, {"sequence": sequence, "msa_name": msa_name,
                                            "gpu_pending": [dict(request, name=previous_name), request],
                                            "submitted_names": [previous_name]})
            with patch.object(pipeline.cache, "load", side_effect=lambda _: cached), \
                    patch.object(pipeline, "hq", side_effect=lambda *args: list(jobs)), \
                    patch.object(adapter, "queue_jobs", side_effect=lambda: list(jobs)), \
                    patch.object(adapter, "任务事件流", side_effect=events), \
                    patch.object(pipeline, "ensure_prefetch"), \
                    patch("af3任务.submit", side_effect=submit_gpu) as submitted:
                adapter.wait([gpu_name])
                submitted.assert_called_once()
                self.assertEqual(jobs[-1]["task_stats"], {"finished": 1})
                self.assertEqual(pipeline.read_state(sequence)["submitted_names"], [previous_name, gpu_name])

    def test_全局非当前批次完成事件同样立即触发收割并忽略历史终态(self):
        适配器 = self.node.load_hq_adapter()
        运行 = [{"id": 7, "name": "s000_htr1a", "task_stats": {"running": 1}}, {"id": 9, "name": "s001_htr1a", "task_stats": {"running": 1}}, {"id": 2, "name": "s002_htr1a", "is_open": False, "task_stats": {"finished": 1}}]
        其他完成 = [运行[0], {"id": 9, "name": "s001_htr1a", "task_stats": {"finished": 1}}, 运行[2]]
        全部完成 = [{"id": 7, "name": "s000_htr1a", "task_stats": {"finished": 1}}, *其他完成[1:]]
        事件 = [{"event": {"type": "task-finished", "job": 2}}, {"event": {"type": "worker-overview"}}, {"event": {"type": "task-finished", "job": 9}}, {"event": {"type": "task-finished", "job": 9}}, {"event": {"type": "task-finished", "job": 7}}]
        回调 = Mock()
        with patch.object(适配器, "queue_jobs", side_effect=[运行, 其他完成, 全部完成]) as 查询, patch.object(适配器, "任务事件流", return_value=iter(事件)), patch("MSA预处理.ensure_prefetch", return_value=None), patch.object(适配器.time, "sleep") as 休眠:
            适配器.wait(["s000_htr1a"], on_poll=回调)
        self.assertEqual(查询.call_count, 3)
        self.assertEqual(回调.call_args_list[1].args[0], 其他完成)
        休眠.assert_not_called()

    def test_事件流断开或server停止均报错且不回退轮询(self):
        适配器 = self.node.load_hq_adapter()
        for 事件 in ([], [{"event": {"type": "server-stop"}}]):
            with self.subTest(事件=事件), patch.object(适配器, "queue_jobs", return_value=[{"id": 7, "name": "s000_htr1a", "task_stats": {"running": 1}}]) as 查询, patch.object(适配器, "任务事件流", return_value=iter(事件)), patch("MSA预处理.advance_pending"), patch("MSA预处理.ensure_prefetch", return_value=None), patch.object(适配器.time, "sleep") as 休眠:
                with self.assertRaisesRegex(RuntimeError, "事件流|server 已停止"):
                    适配器.wait(["s000_htr1a"])
                self.assertEqual(查询.call_count, 1)
                休眠.assert_not_called()

    def test_harvest_does_not_move_active_worker_output(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"PEPOPT_DB_ROOT": directory}):
                result_root = Path(self.db.paths(ensure=True)["results"])
                self.db.register_sequence("s000", self.common.ORIG_TAIL, self.common.SEQ_202)
                sibling = result_root / "s000_asic1a_20261110_120000"
                sibling.mkdir()
                summary = sibling / "s000_asic1a_summary_confidences.json"
                summary.write_text(json.dumps({"iptm": 0.2}))
                self.assertEqual(self.db.harvest_results(exclude_jobs={"s000_asic1a"})[0], 0)
                self.assertTrue(summary.is_file())
                self.assertFalse(Path(self.db.canonical_dir("s000", "ASIC1A")).exists())
                self.assertEqual(self.db.harvest_results()[0], 1)

    def test_等待队列已满时仍增量入库且不递归触发补采(self):
        with tempfile.TemporaryDirectory() as 目录, patch.dict(os.environ, {"PEPOPT_DB_ROOT": 目录, "PEPOPT_RESULTS_DIR": str(Path(目录) / "af3_results")}):
            self.db.paths(ensure=True)
            self.db.register_sequence("s000", self.common.ORIG_TAIL, self.common.SEQ_202)
            结果目录 = Path(self.db.canonical_dir("s000", "HTR1A"))
            结果目录.mkdir()
            (结果目录 / "s000_htr1a_summary_confidences.json").write_text(json.dumps({"iptm": 0.7, "ranking_score": 0.7}), encoding="utf-8")
            适配器 = Mock()
            适配器.waiting_target_counts.return_value = {"HTR1A": 1, "ASIC1A": 1}
            补队列 = self.node.HqQueueRefiller(self.db.PRODUCT_TARGETS, time.time() + 86400, 适配器)
            活动任务 = [{"name": "s100_asic1a", "task_stats": {"running": 1}}]
            with patch.object(self.inf.seq_sample, "ingest_new_records") as 统计入库, patch.object(self.inf, "climb_new_records") as 爬山, patch.object(self.db, "refresh_best"):
                补队列.refill(活动任务)
                self.assertEqual(self.db.load_database()["s000"]["iptm_htr1a"], 0.7)
                self.assertTrue((结果目录 / ".harvested").exists())
                self.assertEqual(self.node.全库靶标缺口(["HTR1A"]), {"HTR1A": 0})
                self.assertEqual(self.inf.增量收割基础结果()[0], 0)
                统计入库.assert_not_called()
                爬山.assert_not_called()
                适配器.submit.assert_not_called()

    def test_提前入库的记录用持久爬山标志恢复且不重复已完成爬山(self):
        with tempfile.TemporaryDirectory() as 目录, patch.dict(os.environ, {"PEPOPT_DB_ROOT": 目录}):
            记录 = [{"tag": 标签, "peptide": self.common.SEQ_202, "iptm_htr1a": "0.7", "iptm_asic1a": "0.3", "obj_n": "5", "obj_climb": 标志} for 标签, 标志 in (("pending", "0"), ("done", "1"))]
            self.db._rewrite_master(记录)
            self.assertEqual(self.db.load_database()["done"]["obj_climb"], 1)
            with patch.object(self.db, "harvest_results", return_value=(0, {}, set())), patch.object(self.db, "refresh_best"), patch.object(self.inf.seq_sample, "ingest_new_records", return_value=0), patch.object(self.inf, "db_evaluated_rows", return_value=[]):
                self.assertEqual(self.inf.harvest_and_report(self.db.PRODUCT_TARGETS), (0, {"pending"}))
                记录[0]["obj_climb"] = "1"
                self.db._rewrite_master(记录)
                self.assertEqual(self.inf.harvest_and_report(self.db.PRODUCT_TARGETS), (0, set()))

    def test_hq_error_never_falls_back_to_direct_execution(self):
        with patch.object(self.node, "run_af3_cycle_hq", side_effect=RuntimeError("HQ unavailable")), \
                patch.object(self.node.subprocess, "run") as direct:
            with self.assertRaisesRegex(RuntimeError, "HQ unavailable"):
                self.node.run_af3_cycle("unused")
            direct.assert_not_called()

    def test_slurm_entry_has_no_direct_execution_fallback(self):
        script = (ROOT / "作业脚本" / "AF3循环作业.sh").read_text()
        self.assertNotIn("PEPOPT_HQ_MODE=0", script)
        self.assertNotIn('eval "$PY_CMD"', script)
        self.assertIn("不允许直跑回退", script)

    def test_partial_hq_submission_fails_immediately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("s000_htr1a", "s000_bin1"):
                (root / f"{name}.json").write_text(json.dumps({"name": name, "modelSeeds": [1]}))
            adapter = Mock()
            adapter.prediction_name = self.node.load_hq_adapter().prediction_name
            adapter.queue_jobs.return_value = []
            adapter.submit.side_effect = ["s000_bin1", RuntimeError("rejected")]
            with patch.object(self.node, "load_hq_adapter", return_value=adapter):
                with self.assertRaisesRegex(RuntimeError, "rejected"):
                    self.node.run_af3_cycle_hq(str(root))
            adapter.wait.assert_not_called()

    def test_补算优先级按全库各靶标缺失序列数计算(self):
        注册表 = {f"s{编号:04d}": {"peptide": "SEQ"} for 编号 in range(1000)}
        评分表 = {标签: {"iptm_htr1a": 0.7, "iptm_asic1a": None} for 标签 in 注册表}
        评分表["s0000"]["iptm_htr1a"] = None
        评分表["s0001"]["iptm_asic1a"] = 0.0
        评分表["s0002"]["iptm_asic1a"] = float("nan")
        评分表["row_only"] = {"iptm_htr1a": 0.7, "iptm_asic1a": None}
        缺口 = self.node.全库靶标缺口(["HTR1A", "ASIC1A"], 注册表, 评分表)
        self.assertEqual(缺口, {"HTR1A": 1, "ASIC1A": 1000})
        self.assertEqual(self.node.resample_priority(缺口["ASIC1A"]), self.node.RESAMPLE_PRIORITY + 1000)
        评分表["s0002"]["iptm_asic1a"] = 0.4
        self.assertEqual(self.node.全库靶标缺口(["ASIC1A"], 注册表, 评分表), {"ASIC1A": 999})
        self.assertEqual(self.node.全库靶标缺口(["ASIC1A"], {}, {}), {"ASIC1A": 0})

    def test_af3_resample_priority_grows_with_deficit(self):
        priority = self.node.resample_priority
        self.assertGreater(priority(1), 0)
        self.assertGreater(priority(4), priority(1))
        self.assertGreater(priority(9), priority(4))
        spec = importlib.util.spec_from_file_location("af3_resample_wait", ROOT / "af3适配" / "af3任务.py")
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        with patch.object(adapter, "queue_jobs", return_value=[{"id": 7, "name": "s000_htr1a", "task_stats": {"running": 1}}]), \
            patch("MSA预处理.advance_pending"), \
                patch("MSA预处理.ensure_prefetch", return_value=None), \
                self.assertRaisesRegex(RuntimeError, "refill failed"):
            adapter.wait(["s000_htr1a"], on_poll=Mock(side_effect=RuntimeError("refill failed")))

    def test_hq_failed_or_missing_task_is_not_success(self):
        spec = importlib.util.spec_from_file_location("af3_strict_wait", ROOT / "af3适配" / "af3任务.py")
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        for state in ("failed", "canceled", "aborted", "unknown"):
            with self.subTest(state=state), patch.object(adapter, "queue_jobs", return_value=[{"id": 7, "name": "s000_htr1a", "task_stats": {state: 1}}]), patch("MSA预处理.advance_pending"), patch("MSA预处理.ensure_prefetch", return_value=None), self.assertRaisesRegex(RuntimeError, "未成功完成|状态异常"):
                adapter.wait(["s000_htr1a"])
        with patch.object(adapter, "queue_jobs", return_value=[{"id": 7, "name": "s001_htr1a", "task_stats": {"finished": 1}}]), patch("MSA预处理.advance_pending"), self.assertRaises(adapter.任务丢失) as 错误:
            adapter.wait(["s000_htr1a"])
        self.assertEqual(错误.exception.missing, ["s000_htr1a"])

    def test_hq_submission_propagates_per_task_priorities(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["s000_htr1a", "s001_htr1a", "s002_htr1a"]
            for index, name in enumerate([*names, names[0]]):
                (root / f"input-{index}.json").write_text(json.dumps({"name": name, "modelSeeds": [1]}))
            priorities = {names[1]: self.node.resample_priority(4),
                          names[2]: self.node.resample_priority(1)}
            adapter = Mock()
            adapter.prediction_name = self.node.load_hq_adapter().prediction_name
            adapter.queue_jobs.return_value = []
            ordered_names = [names[1], names[2], names[0]]
            adapter.submit.side_effect = ordered_names
            with patch.object(self.node, "load_hq_adapter", return_value=adapter):
                self.node.run_af3_cycle(str(root), priority=priorities)
            adapter.wait.assert_called_once_with(ordered_names, on_poll=self.node._HQ_REFILL)
            self.assertEqual([call.kwargs["priority"]
                              for call in adapter.submit.call_args_list],
                             [priorities[names[1]], priorities[names[2]], 0])
            self.assertEqual([call.kwargs["name"] for call in adapter.submit.call_args_list],
                             ordered_names)

    def test_resample_consolidation_passes_sample_deficits(self):
        module = self.inf.seq_sample
        fits = {f"s{index:03d}": Mock(max_x=0.8 - index / 10, n=1)
                for index in range(4)}
        fits["s000"].prob_gt.return_value = 1.0
        fits["s001"].prob_gt.return_value = 0.5
        fits["s002"].prob_gt.return_value = 0.75

        def request_samples(records, sampler):
            sampler("s001")
            sampler("s002")
            sampler("s000")
            return {"added": 0, "rounds": 1, "capped": 0}

        sampler = Mock(return_value={})
        with patch.object(self.db, "load_database", return_value=dict.fromkeys(fits, {})), \
                patch.object(self.db, "load_obj_fit", side_effect=fits.get), \
                patch.object(self.db, "save_obj_stats"), \
                patch.object(module, "consolidation_pass", side_effect=request_samples), \
                patch.dict(os.environ, {"PEPOPT_RESAMPLE_TAGS": "2"}):
            module.run_consolidation(sampler)
        sampler.assert_called_once_with(["s000", "s002"], n={"s000": 3, "s002": 2})

    def test_resample_job_labels_use_each_records_sample_deficit(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"PEPOPT_DB_ROOT": directory}):
            rows = {tag: {"peptide": self.common.SEQ_202} for tag in ("s000", "s001")}
            factors = ({"HTR1A": [0.5]}, {"ASIC1A": 0.5})
            timestamp = time.time()
            with patch.object(self.node.time, "time", return_value=timestamp), \
                    patch.object(self.db, "load_database", return_value=rows), \
                    patch.object(self.db, "results_dir", return_value=directory), \
                    patch.object(self.node.seq_sample, "collect_product_factors", return_value=factors), \
                    patch.object(self.db, "extract_sample_iptms", return_value=[0.6]), \
                    patch.object(self.node, "run_af3_cycle", return_value=0) as run:
                for _ in range(2):
                    result = self.node.make_resample_fn(timestamp + 86400)(
                        ["s000", "s001"], n={"s000": 7, "s001": 1})
            self.assertEqual(set(result), {"s000", "s001"})
            first_labels, second_labels = [call.kwargs["priority"] for call in run.call_args_list]
            self.assertEqual({name.rsplit("_s", 1)[1] for name in first_labels}, {"100002"})
            self.assertEqual({name.rsplit("_s", 1)[1] for name in second_labels}, {"100003"})
            labels = run.call_args.kwargs["priority"]
            self.assertEqual({name.split("_", 1)[0]: value for name, value in labels.items()},
                             {"s000": self.node.resample_priority(7),
                              "s001": self.node.resample_priority(1)})

    def test_bo_and_sequential_use_same_product(self):
        bo = self.inf.bo
        bo.set_active_targets(self.db.PRODUCT_TARGETS)
        row = {"iptm_htr1a": 0.9, "iptm_bin1": 0.8,
               "iptm_unc13c": 0.7, "iptm_asic1a": 0.6}
        self.assertAlmostEqual(bo.objective_of(row), 0.54)
        samples = self.inf.seq_sample.build_product_samples(
            {"ASIC1A": [0.6, 0.5]}, {"HTR1A": 0.9})
        self.assertEqual(len(samples), 2)
        for got, expected in zip(samples, [0.54, 0.45]):
            self.assertAlmostEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
