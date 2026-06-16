"""
GPT-SoVITS TTS 插件 for AstrBot
通过调用本地 GPT-SoVITS api_v2.py 的 /tts 接口，将文本合成为语音，
并以 QQ 语音消息 (Record) 的形式发送。

使用方法:
  1. 确保 GPT-SoVITS 的 api_v2.py 已启动: python api_v2.py
  2. 在 AstrBot 插件管理面板中配置参考音频路径等参数
  3. 在 QQ 中发送 /tts <文本> 即可触发语音合成
"""
import os
import tempfile
import asyncio

import aiohttp
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star, register
import astrbot.api.message_components as Comp


@register(
    "gpt_sovits_tts",
    "user",
    "调用本地 GPT-SoVITS 将文本合成为语音并通过 QQ 语音消息发送",
    "1.0.0",
    "https://github.com/linglinlinglin/astrbot-GPT-SoVITS-tts",
)
class GPTSoVITSTTS(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config

    @filter.command("tts")
    async def tts_command(self, event: AstrMessageEvent):
        """处理 /tts <文本> 指令，调用 GPT-SoVITS 合成语音后以 Record 消息发送"""
        # 从消息中提取命令后的文本
        message = event.message_str.strip()
        if message.startswith("/tts"):
            text = message[4:].strip()
        elif message.startswith("tts"):
            text = message[3:].strip()
        else:
            text = message

        if not text:
            yield event.plain_result("请提供要合成的文本，例如：/tts 你好世界")
            return

        # 读取配置
        api_url = self.config.get("tts_api_url", "http://127.0.0.1:9880/tts")
        ref_audio_path = self.config.get("ref_audio_path", "")
        prompt_text = self.config.get("prompt_text", "")
        prompt_lang = self.config.get("prompt_lang", "zh")
        text_lang = self.config.get("text_lang", "zh")
        temperature = self.config.get("temperature", 1.0)
        top_k = self.config.get("top_k", 15)
        top_p = self.config.get("top_p", 1.0)
        speed_factor = self.config.get("speed_factor", 1.0)
        batch_size = self.config.get("batch_size", 1)
        text_split_method = self.config.get("text_split_method", "cut5")
        request_timeout = self.config.get("request_timeout", 120)
        wait_message = self.config.get("wait_message", "正在生成语音，请稍候...")

        if not ref_audio_path:
            yield event.plain_result(
                "未配置参考音频路径，请在插件配置中设置 ref_audio_path（参考音频路径）"
            )
            return

        if wait_message:
            yield event.plain_result(wait_message)

        payload = {
            "text": text,
            "text_lang": text_lang,
            "ref_audio_path": ref_audio_path,
            "prompt_text": prompt_text,
            "prompt_lang": prompt_lang,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "speed_factor": speed_factor,
            "batch_size": batch_size,
            "text_split_method": text_split_method,
            "streaming_mode": False,
            "media_type": "wav",
        }

        logger.info(f"[GPT-SoVITS-TTS] 请求合成: {text[:50]}... (lang={text_lang})")

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    api_url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=request_timeout),
                ) as resp:
                    if resp.status == 400:
                        error_data = await resp.json()
                        err_msg = error_data.get("message", "未知错误")
                        yield event.plain_result(f"TTS 合成失败: {err_msg}")
                        return

                    if resp.status != 200:
                        yield event.plain_result(f"TTS 服务异常 (HTTP {resp.status})")
                        return

                    audio_data = await resp.read()

                    if not audio_data or len(audio_data) < 100:
                        yield event.plain_result(
                            "TTS 返回的音频数据为空，请检查参考音频和模型配置"
                        )
                        return

        except asyncio.TimeoutError:
            yield event.plain_result(
                "调用 TTS 服务超时，请检查 GPT-SoVITS API 是否正常启动"
            )
            return
        except aiohttp.ClientConnectorError:
            yield event.plain_result(
                f"无法连接 TTS 服务 ({api_url})，请确认 GPT-SoVITS api_v2.py 已启动"
            )
            return
        except Exception as e:
            logger.error(f"[GPT-SoVITS-TTS] API 调用异常: {type(e).__name__}: {e}")
            yield event.plain_result(f"调用 TTS 服务出错: {type(e).__name__}: {e}")
            return

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
                tmp.write(audio_data)

            yield event.chain_result([Comp.Record(file=tmp_path, url=tmp_path)])

            logger.info(f"[GPT-SoVITS-TTS] 语音发送成功: {text[:50]}...")

        except Exception as e:
            logger.error(f"[GPT-SoVITS-TTS] 发送语音失败: {e}")
            yield event.plain_result(f"发送语音消息失败: {e}")
        finally:
            if tmp_path:
                asyncio.create_task(self._cleanup_temp_file(tmp_path))

    async def _cleanup_temp_file(self, path: str):
        """延迟清理临时文件，等待消息发送完成"""
        await asyncio.sleep(5)
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass
