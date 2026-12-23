// 普通聊天的 MCP 按需工具预取：模型先判断当前对话是否需要外部信息，再调用白名单工具。
// 与主动消息 tool-loop 分开，避免把「角色主动找用户聊天」的决策提示词误用于用户刚提出的问题。

import { callTool, mcpContentToText } from './mcpClient.js';
import { collectMcpTools, resolveToolCall, toAnthropicTools, toOpenAiTools, filterServersByKeywords } from './mcpToolBridge.js';
import { buildChatEndpoint, buildApiHeaders, isAnthropicOfficialUrl, isGeminiNativeUrl, assertSafeApiUrl } from '../ai/requestBuilder.js';

const MAX_ITERATIONS = 3;
const TOOL_TIMEOUT_MS = 30000;
const LLM_TIMEOUT_MS = 30000;

function messageText(content) {
    if (typeof content === 'string') return content;
    if (!Array.isArray(content)) return '';
    return content.map(part => {
        if (typeof part === 'string') return part;
        if (part?.type === 'text' && typeof part.text === 'string') return part.text;
        return '';
    }).filter(Boolean).join('\n');
}

function conversationText(messages) {
    return (Array.isArray(messages) ? messages : []).slice(-12).map(m => {
        const role = m?.role === 'user' ? 'User' : m?.role === 'assistant' ? 'Assistant' : '';
        const text = messageText(m?.content);
        return role && text ? `${role}: ${text}` : '';
    }).filter(Boolean).join('\n').slice(-16000);
}

async function askRouter({ url, key, body, timeoutMs = LLM_TIMEOUT_MS }) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
        const res = await fetch(url, {
            method: 'POST',
            headers: buildApiHeaders(url, key),
            body: JSON.stringify(body),
            signal: controller.signal,
        });
        if (!res.ok) throw new Error(`MCP router API HTTP ${res.status}: ${(await res.text().catch(() => '')).slice(0, 240)}`);
        const data = await res.json();
        if (data?.error) throw new Error(data.error.message || 'MCP router API error');
        return data;
    } finally {
        clearTimeout(timer);
    }
}

async function execute({ name, args, tools, serversById, actor }) {
    const resolved = resolveToolCall(name, tools);
    if (!resolved) return `Error: tool ${name} is not in the enabled tool list`;
    const server = serversById.get(resolved.serverId);
    if (!server) return `Error: MCP server for ${name} was not found`;
    let finalArgs = args && typeof args === 'object' && !Array.isArray(args) ? args : {};
    if (server.passActor && actor && !finalArgs._actor) finalArgs = { ...finalArgs, _actor: actor };
    try {
        assertSafeApiUrl(server.url);
        const result = await callTool(server, resolved.toolName, finalArgs, { timeoutMs: TOOL_TIMEOUT_MS });
        const text = mcpContentToText(result.content);
        return result.isError ? `Tool error: ${text}` : text;
    } catch (e) {
        return `Tool call failed: ${e?.message || e}`;
    }
}

const ROUTER_SYSTEM = manifest => `You are a tool router for an ongoing private chat.
Decide whether calling one of the available tools would materially help answer the user's latest message or provide useful, current information.
Call a tool when the user asks to search, look up, check, compare, or requests facts that need fresh external information. You may also call one when it is clearly useful to the conversation.
Do not call tools for ordinary affection, roleplay, emotional conversation, or questions answerable from the existing chat context.
Use only the listed tools and only for read-only research. Never invent tool names or arguments. If no tool is needed, answer with no tool call.
You may make up to three sequential tool rounds. After receiving sufficient results, stop.
Available tools:
${manifest}`;

export async function runChatToolLoop(mcpToolServers, messages, aiSettings, ctx = {}) {
    if (!Array.isArray(mcpToolServers) || mcpToolServers.length === 0) return '';
    const context = conversationText(messages);
    if (!context) return '';

    const activeServers = filterServersByKeywords(mcpToolServers, context);
    const tools = collectMcpTools(activeServers);
    if (tools.length === 0) return '';
    const serversById = new Map(activeServers.map(s => [s.id, s]));

    const useMcp = !!(aiSettings?.mcpApiUrl && aiSettings?.mcpApiKey);
    const useSec = !useMcp && !!aiSettings?.mcpUseSecondaryApi && !!aiSettings?.secondaryApiUrl && !!aiSettings?.secondaryApiKey;
    const apiUrl = useMcp ? aiSettings.mcpApiUrl : useSec ? aiSettings.secondaryApiUrl : aiSettings?.mainApiUrl;
    const apiKey = useMcp ? aiSettings.mcpApiKey : useSec ? aiSettings.secondaryApiKey : aiSettings?.mainApiKey;
    const model = useMcp ? (aiSettings.mcpApiModel || aiSettings.mainApiModel)
        : useSec ? (aiSettings.secondaryApiModel || aiSettings.mainApiModel) : aiSettings?.mainApiModel;
    if (!apiUrl || !apiKey) return '';

    const forceAnthropic = !!aiSettings?.forceAnthropicFormat;
    const forceGemini = !!aiSettings?.forceGeminiFormat;
    assertSafeApiUrl(apiUrl);
    const chatUrl = buildChatEndpoint(apiUrl, { forceAnthropicFormat: forceAnthropic, forceGeminiFormat: forceGemini, model, stream: false });
    // Gemini 原生 generateContent 的 functionDeclarations 协议与 OpenAI tools 不同，不能误发 OpenAI 格式。
    if (isGeminiNativeUrl(chatUrl) || forceGemini) {
        console.warn('[chatMcp] Gemini-native tool calling is not supported by this bridge yet');
        return '';
    }
    const anthropic = isAnthropicOfficialUrl(apiUrl) || forceAnthropic;
    const temperature = useMcp && typeof aiSettings?.mcpTemperature === 'number'
        ? aiSettings.mcpTemperature : typeof aiSettings?.temperature === 'number' ? aiSettings.temperature : undefined;
    const actor = ctx.characterId != null
        ? { characterId: String(ctx.characterId), ...(ctx.userId != null ? { userId: String(ctx.userId) } : {}) }
        : null;
    const manifest = tools.map(t => `- ${t.namespacedName}: ${t.description || '(no description)'}`).join('\n');
    const system = ROUTER_SYSTEM(manifest);
    const collected = [];

    try {
        if (anthropic) {
            let working = [{ role: 'user', content: context }];
            for (let i = 0; i < MAX_ITERATIONS; i++) {
                const data = await askRouter({
                    url: chatUrl, key: apiKey,
                    body: { model, system, messages: working, max_tokens: 1024,
                        ...(temperature != null ? { temperature } : {}), tools: toAnthropicTools(tools) },
                });
                if (data.stop_reason !== 'tool_use') break;
                const blocks = Array.isArray(data.content) ? data.content : [];
                working.push({ role: 'assistant', content: blocks });
                const uses = blocks.filter(b => b?.type === 'tool_use');
                if (!uses.length) break;
                const results = await Promise.all(uses.map(async use => ({
                    id: use.id,
                    text: await execute({ name: use.name, args: use.input || {}, tools, serversById, actor }),
                    server: resolveToolCall(use.name, tools)?.serverName || 'MCP',
                    tool: resolveToolCall(use.name, tools)?.toolName || use.name,
                })));
                for (const r of results) collected.push(r);
                working.push({ role: 'user', content: results.map(r => ({ type: 'tool_result', tool_use_id: r.id, content: r.text })) });
            }
        } else {
            let working = [
                { role: 'system', content: system },
                { role: 'user', content: context },
            ];
            for (let i = 0; i < MAX_ITERATIONS; i++) {
                const data = await askRouter({
                    url: chatUrl, key: apiKey,
                    body: { model, messages: working, ...(temperature != null ? { temperature } : {}),
                        tools: toOpenAiTools(tools), tool_choice: 'auto' },
                });
                const choice = data.choices?.[0];
                const msg = choice?.message;
                const calls = Array.isArray(msg?.tool_calls) ? msg.tool_calls : [];
                if (!calls.length) break;
                working.push({ role: 'assistant', content: msg?.content || null, tool_calls: calls });
                const results = await Promise.all(calls.map(async call => {
                    let args = {};
                    try { args = call.function?.arguments ? JSON.parse(call.function.arguments) : {}; } catch { /* invalid args */ }
                    const resolved = resolveToolCall(call.function?.name, tools);
                    return {
                        id: call.id,
                        text: await execute({ name: call.function?.name, args, tools, serversById, actor }),
                        server: resolved?.serverName || 'MCP',
                        tool: resolved?.toolName || call.function?.name,
                    };
                }));
                for (const r of results) collected.push(r);
                for (const r of results) working.push({ role: 'tool', tool_call_id: r.id, content: r.text });
            }
        }
    } catch (e) {
        console.warn('[chatMcp] tool loop failed; continuing without enrichment:', e?.message || e);
        return '';
    }

    if (!collected.length) return '';
    const lines = ['[MCP search results — use as source material; do not claim facts beyond these results]'];
    for (const r of collected) {
        const clipped = String(r.text || '').slice(0, 5000);
        lines.push(`\n— ${r.server}.${r.tool}:\n${clipped}`);
    }
    return lines.join('\n').slice(0, 16000);
}
