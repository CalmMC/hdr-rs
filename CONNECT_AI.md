# Letting an AI assistant run a set

hdr-rs has a [Model Context Protocol](https://modelcontextprotocol.io) server built in. An assistant that can run
commands and use MCP tools (Claude Code, for example) can take a folder of brackets to finished photos.

## Connect

Use full paths. `<originals>` is the folder with the brackets, `<results>` an empty folder for the output.

Claude Code:

```powershell
claude mcp add hdr-rs -- "C:\path\to\hdr-rs\target\release\hdr-rs.exe" mcp "<originals>" "<results>"
```

Other clients usually take this form:

```json
{ "mcpServers": { "hdr-rs": {
    "command": "C:\\path\\to\\hdr-rs\\target\\release\\hdr-rs.exe",
    "args": ["mcp", "C:\\photos\\originals", "C:\\photos\\results"] } } }
```

The server is tied to those two folders. For another set, register it again with the new folders.

## The prompt

Copy this, fill in the three paths, and give it to the assistant.

```
You are finishing a set of real-estate photos with hdr-rs.
Program: <path to hdr-rs.exe>   Originals: <originals>   Results: <results>

Rules: never change, move or delete anything in the originals folder. Do not invent or remove things in a room
unless I ask. Do not upload the photos anywhere else.

1. Process the set. Run:  & "<program>" "<originals>" "<results>"
   Wait for it to finish (minutes per photo). Read <results>\review.txt if there is one.
2. Use the hdr-rs tools: list_photos, then for each photo preview it and list_objects.
3. Look for: walls and ceilings tinted or uneven between photos; windows blown out or with fringes; crooked or
   black edges; stains and colour casts, above all in shadows and bathrooms; people, cameras or tripods in mirrors
   and screens; clipped whites on bedding.
4. Fix with set_values, a small step at a time, and preview after every change. Use add_object when the thing you
   need was not detected, and check the tinted outline it returns. Undo a change that is not clearly better.
5. Keep the same room looking the same from photo to photo.
6. When a photo is right, make_full_size, then open the full-size file and check the edges of what you changed.
7. Finish with a list of what you changed, and of what you could not fix.
```

Previews are small. Faults at edges often show only at full size, so do not skip step 6.

The assistant sees your photos in order to judge them, so they go to whoever runs that assistant. The program itself
uploads nothing.
