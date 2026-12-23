import test from 'node:test';
import assert from 'node:assert/strict';
import { buildChatEndpoint, isGeminiNativeUrl } from '../src/ai/requestBuilder.js';
import { toGeminiSchema, toGeminiTools } from '../src/mcp/chatToolLoop.js';

test('Gemini native base URL builds a generateContent endpoint', () => {
    assert.equal(
        buildChatEndpoint('https://generativelanguage.googleapis.com/v1beta', {
            model: 'gemini-2.5-flash', forceGeminiFormat: true,
        }),
        'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent',
    );
});

test('complete Gemini endpoint is not duplicated and query parameters survive', () => {
    const input = 'https://proxy.example/v1beta/models/gemini-2.5-flash:generateContent?key=test-key';
    assert.equal(
        buildChatEndpoint(input, { model: 'gemini-2.5-flash', stream: true }),
        'https://proxy.example/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse&key=test-key',
    );
    assert.equal(isGeminiNativeUrl(input), true);
});

test('Gemini schema adapter converts nested JSON Schema types', () => {
    assert.deepEqual(toGeminiSchema({
        type: 'object',
        required: ['query'],
        properties: {
            query: { type: 'string', description: 'Search phrase' },
            limit: { type: 'integer', enum: [5, 10] },
            sort: { type: 'string', enum: ['newest', 'popular'] },
            tags: { type: 'array', minItems: 1, maxItems: 4, items: { type: 'string', minLength: 2 } },
            filters: {
                type: 'object',
                properties: { recent: { type: 'boolean' } },
            },
        },
        additionalProperties: false,
    }), {
        type: 'OBJECT',
        required: ['query'],
        properties: {
            query: { type: 'STRING', description: 'Search phrase' },
            limit: { type: 'INTEGER' },
            sort: { type: 'STRING', enum: ['newest', 'popular'] },
            tags: { type: 'ARRAY', minItems: '1', maxItems: '4', items: { type: 'STRING', minLength: '2' } },
            filters: {
                type: 'OBJECT',
                properties: { recent: { type: 'BOOLEAN' } },
            },
        },
    });
});

test('Gemini tool declarations retain names and descriptions', () => {
    assert.deepEqual(toGeminiTools([{
        namespacedName: 'mcp_xhs__xhs_search_note',
        serverName: 'XHS',
        description: 'Search notes',
        inputSchema: { type: 'object', properties: { keyword: { type: 'string' } } },
    }]), [{
        functionDeclarations: [{
            name: 'mcp_xhs__xhs_search_note',
            description: '[XHS] Search notes',
            parameters: {
                type: 'OBJECT',
                properties: { keyword: { type: 'STRING' } },
            },
        }],
    }]);
});
