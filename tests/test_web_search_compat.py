"""AstrBot 搜索工具新旧路径兼容性的离线回归测试。"""

import asyncio
import builtins
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


NEW_WEB_SEARCH_PATH = "astrbot.core.astr_agent_runtime.tools"
OLD_WEB_SEARCH_PATH = "astrbot.core.tools"
SEARCH_RESULT = json.dumps(
    {
        "results": [
            {
                "title": "测试梗",
                "url": "https://example.com/meme",
                "snippet": "这是一个用于离线测试的梗释义。",
            }
        ]
    },
    ensure_ascii=False,
)


def _identity_decorator(*_args, **_kwargs):
    def decorate(func):
        return func

    return decorate


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _load_plugin_module():
    """用最小桩加载真实 main.py，不依赖已安装的 AstrBot / Quart。"""
    logger = Mock()

    class StarStub:
        def __init__(self, context):
            self.context = context

    filter_stub = SimpleNamespace(
        command=_identity_decorator,
        on_llm_request=_identity_decorator,
    )
    astrbot = _module("astrbot")
    astrbot.__path__ = []
    api = _module("astrbot.api", llm_tool=_identity_decorator, logger=logger)
    api.__path__ = []
    event = _module(
        "astrbot.api.event",
        AstrMessageEvent=type("AstrMessageEvent", (), {}),
        filter=filter_stub,
    )
    star = _module(
        "astrbot.api.star",
        Context=type("Context", (), {}),
        Star=StarStub,
        register=_identity_decorator,
    )

    pil = _module("PIL")
    pil.__path__ = []
    pil.Image = _module("PIL.Image")
    pil.ImageDraw = _module("PIL.ImageDraw")
    pil.ImageFont = _module(
        "PIL.ImageFont", FreeTypeFont=type("FreeTypeFont", (), {})
    )
    quart = _module(
        "quart",
        jsonify=lambda *_args, **_kwargs: None,
        request=SimpleNamespace(),
    )
    aiohttp = _module(
        "aiohttp",
        ClientSession=type("ClientSession", (), {}),
        ClientTimeout=type("ClientTimeout", (), {}),
    )

    stubs = {
        "astrbot": astrbot,
        "astrbot.api": api,
        "astrbot.api.event": event,
        "astrbot.api.star": star,
        "PIL": pil,
        "PIL.Image": pil.Image,
        "PIL.ImageDraw": pil.ImageDraw,
        "PIL.ImageFont": pil.ImageFont,
        "quart": quart,
        "aiohttp": aiohttp,
    }
    main_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("memewiki_under_test", main_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


def _search_module(label: str, *, result=SEARCH_RESULT, error=None, delay=None):
    """构造与 4.30 _get_runtime 访问方式一致的假搜索工具。"""
    calls = []

    class DeepSeekWebSearchTool:
        async def call(self, context, **kwargs):
            agent_context = context.context
            event = agent_context.event
            config = agent_context.context.get_config(umo=event.unified_msg_origin)
            calls.append(
                {
                    "wrapper": context,
                    "event": event,
                    "config": config,
                    "kwargs": kwargs,
                }
            )
            if delay is not None:
                await asyncio.sleep(delay)
            if error is not None:
                raise error
            return result

    module = _module(label, DeepSeekWebSearchTool=DeepSeekWebSearchTool)
    return module, calls


class FakeContext:
    def __init__(self):
        self.config_calls = []

    def get_config(self, umo=None):
        self.config_calls.append(umo)
        return {
            "provider_settings": {
                "web_search": True,
                "websearch_provider": "deepseek",
            }
        }


class WebSearchCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.plugin_module = _load_plugin_module()

    def setUp(self):
        self.plugin_module.logger = Mock()
        self.context = FakeContext()
        self.event = SimpleNamespace(unified_msg_origin="offline:test")
        self.plugin = object.__new__(self.plugin_module.MemeWiki)
        self.plugin.context = self.context
        self.plugin.config = {"search_timeout": 1}

    async def _run_search(self, new_module, old_module):
        attempts = []
        real_import = builtins.__import__

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == NEW_WEB_SEARCH_PATH:
                attempts.append(name)
                if new_module is None:
                    raise ModuleNotFoundError(
                        f"No module named '{name}'", name=name
                    )
                return SimpleNamespace(web_search_tools=new_module)
            if name == OLD_WEB_SEARCH_PATH:
                attempts.append(name)
                if old_module is None:
                    raise ModuleNotFoundError(
                        f"No module named '{name}'", name=name
                    )
                return SimpleNamespace(web_search_tools=old_module)
            return real_import(name, globals, locals, fromlist, level)

        with patch.object(builtins, "__import__", fake_import):
            result = await self.plugin._astrbot_search(self.event, "测试梗")
        return result, attempts

    async def test_new_path_is_preferred_and_receives_required_context(self):
        new_module, new_calls = _search_module("new_web_search_tools")
        old_module, old_calls = _search_module("old_web_search_tools")

        result, attempts = await self._run_search(new_module, old_module)

        self.assertEqual(result, "1. 测试梗 —— 这是一个用于离线测试的梗释义。")
        self.assertEqual(attempts, [NEW_WEB_SEARCH_PATH])
        self.assertEqual(len(new_calls), 1)
        self.assertEqual(old_calls, [])
        call = new_calls[0]
        self.assertIs(call["wrapper"].context.event, self.event)
        self.assertIs(call["wrapper"].context.context, self.context)
        self.assertEqual(call["kwargs"], {"query": "测试梗", "count": 5})
        self.assertEqual(self.context.config_calls, ["offline:test", "offline:test"])

    async def test_old_path_is_used_when_new_path_is_missing(self):
        new_module, new_calls = _search_module("new_web_search_tools")
        old_module, old_calls = _search_module("old_web_search_tools")

        result, attempts = await self._run_search(None, old_module)

        self.assertEqual(result, "1. 测试梗 —— 这是一个用于离线测试的梗释义。")
        self.assertEqual(attempts, [NEW_WEB_SEARCH_PATH, OLD_WEB_SEARCH_PATH])
        self.assertEqual(new_calls, [])
        self.assertEqual(len(old_calls), 1)
        self.assertIs(old_calls[0]["wrapper"].context.context, self.context)

    async def test_tool_exception_degrades_to_empty_result(self):
        new_module, _ = _search_module(
            "new_web_search_tools", error=RuntimeError("offline failure")
        )

        result, attempts = await self._run_search(new_module, None)

        self.assertEqual(result, "")
        self.assertEqual(attempts, [NEW_WEB_SEARCH_PATH])
        self.assertTrue(self.plugin_module.logger.warning.called)
        self.assertIn(
            "RuntimeError", self.plugin_module.logger.warning.call_args.args[0]
        )

    async def test_tool_error_result_degrades_to_empty_result(self):
        new_module, _ = _search_module(
            "new_web_search_tools", result="Error: provider unavailable"
        )

        result, _ = await self._run_search(new_module, None)

        self.assertEqual(result, "")
        self.assertTrue(self.plugin_module.logger.info.called)

    async def test_timeout_degrades_to_empty_result(self):
        new_module, _ = _search_module(
            "new_web_search_tools", delay=1
        )
        self.plugin.config["search_timeout"] = 0.01

        result, _ = await self._run_search(new_module, None)

        self.assertEqual(result, "")
        self.assertTrue(self.plugin_module.logger.info.called)
        self.assertIn("超时", self.plugin_module.logger.info.call_args.args[0])

    async def test_missing_both_paths_degrades_to_empty_result(self):
        result, attempts = await self._run_search(None, None)

        self.assertEqual(result, "")
        self.assertEqual(attempts, [NEW_WEB_SEARCH_PATH, OLD_WEB_SEARCH_PATH])
        self.assertTrue(self.plugin_module.logger.warning.called)


if __name__ == "__main__":
    unittest.main()
