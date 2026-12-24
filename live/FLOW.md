# How FlashCUA operates a desktop

## 1. Live architecture

The desktop client sees the screen and operates the mouse and keyboard. A Modal worker runs the session and decides what to do next. This diagram follows the default Qwen4 profile.

```mermaid
flowchart TB
    U([User]) -->|Text or speech| C
    subgraph Local["User's computer"]
        C["FlashCUA client<br/>macOS app or Linux CLI"]
        D["Desktop applications"]
        D -->|Screen pixels| C
        C -->|Mouse and keyboard events| D
    end
    subgraph Remote["Selected Modal worker"]
        S["Live session<br/>Reconstruct frames and track actions"]
        A["Optional speech recognition"]
        H["Conversation history<br/>Instructions, screenshots and replies"]
        V["Patched vLLM on one B300 or B200<br/>Qwen4-35B-A3B"]
        S -->|Microphone audio| A
        A -->|Transcript| S
        S <-->|Read and update| H
        S -->|Prompt tokens and images| V
        V -->|Generated tokens| S
    end
    C -->|Frames, input and action status| S
    S -->|Streamed RIL actions| C
```

**Startup.** [The launcher](serve.sh) starts candidate workers. [The controller](modal_live.py) probes them and selects the lowest measured round trip. Only the selected worker loads the model and [warms it up](server.py) on synthetic screens.

**Connection.** The relay helps the peers find each other. The [Rust transport](net/src/lib.rs) then carries live traffic directly over QUIC datagrams. The [session](session.py) calls vLLM through its Python engine interface. The macOS app can also transcribe speech locally and send text.

## 2. A live task from instruction to completion

Suppose the search box is visible and the user asks the [Linux client](cli.py) to click it and type “Paris”. This example starts with a warm worker and assumes the model combines both steps in one reply.

```mermaid
sequenceDiagram
    actor U as User
    participant C as Linux client
    participant D as Desktop
    participant S as Live session
    participant V as Qwen4 via vLLM
    U->>C: Click the search box and type Paris
    C->>S: Connect and exchange session settings
    C->>D: Capture the screen
    D-->>C: Pixels and pointer position
    C->>S: First full frame, then typed instruction
    Note over C,S: Capture continues while the model works
    S->>S: Select the newest eligible frame and build the prompt
    S->>V: Submit history, screen and instruction
    V->>V: Reuse cached context and process new input
    V-->>S: Generate the click step
    S-->>C: Stream action text so far
    C->>D: Click the search box
    V-->>S: Generate the typing step
    S-->>C: Stream updated action text
    C->>D: Type Paris
    C->>S: Report step times and any errors
    C->>D: Capture again after the action
    C->>S: Frame changes and last applied action ID
    S->>V: Check the updated screen against the task
    alt Task complete
        V-->>S: done!
        S-->>C: Forward completion
        C-->>U: Report success
    else More work needed
        V-->>S: Next action or wait
        S-->>C: Continue the action and capture loop
    end
```

**Why the click can happen early.** [RIL](prompt.txt) is the command language for desktop actions. The server sends the action text generated so far. The client reads only the new portion and executes each complete step as it arrives. A repeated packet therefore does not trigger a second click.

**How the loop avoids stale screens.** The client reports step timing separately from the last fully applied action ID carried by each frame. For an ordinary follow-up, [the session](session.py#L546) waits for an unused frame whose ID shows the previous action was applied. After 1.5 seconds it can accept a newer frame without that confirmation. A new instruction can also trigger a turn before a fresh frame arrives.

## 3. The same loop on one machine with ninfer

[The local launcher](local.sh) runs everything on one computer. The client, the transport, the turn loop and RIL are the same as above. [ninfer.py](ninfer.py) takes the place of vLLM's Python interface and talks to a ninfer server over HTTP, at the route `/v1/chat/serialized` of ninfer's branch `flashcua-live`.

```mermaid
flowchart TB
    U([User]) -->|Typed text| C
    subgraph Machine["One Linux computer with an RTX 5090"]
        C["FlashCUA client<br/>Linux CLI"]
        D["X11 desktop or Xvfb"]
        S["Live session<br/>Reconstruct frames and track actions"]
        H["Conversation history<br/>Text, answer tokens and screenshot names"]
        M["Shared memory<br/>Raw pixels of new screenshots"]
        N["ninfer server, already running<br/>Qwen4-35B-A3B with DFlash2"]
        D -->|Screen pixels| C
        C -->|Mouse and keyboard events| D
        C -->|Frames, input and action status over loopback QUIC| S
        S -->|Streamed RIL actions| C
        S <-->|Read and update| H
        S -->|Prompt pieces, RIL grammar and cache marks| N
        S -->|New screenshots only| M
        M --> N
        N -->|Streamed thinking and action| S
    end
```

**One turn.** The session sends the whole conversation each time, but in a short form: text, the tokens of earlier answers as ninfer reported them, and a name for each screenshot. Only the pixels of new screenshots go along, uncompressed and through shared memory. ninfer keeps each screenshot prepared for the vision model under its name. A request for a long conversation is about 23 kB.

ninfer recognizes the part of the prompt it has already read and continues from there, so an ordinary turn reads only the new screenshot and its time stamp, about 960 tokens at 1280×736. The answer streams back while DFlash2 drafts up to seven tokens per step.

**Names of screenshots.** ninfer trusts a name: the same name must always mean the same pixels. Each session has a random ID that is part of its names. So two sessions never share a name, and other users of the server cannot guess one to look at a screenshot. If ninfer no longer has a screenshot, it refuses the request before any work starts, and the session sends the pixels again. It keeps them for as long as a prompt shows the screenshot.

**Cache marks.** ninfer can continue only from places where it kept the model's state. It keeps the end of a finished answer by itself. The session marks two more: the end of the system prompt and the end of the small screenshots. When a batch of screenshots becomes small, ninfer continues from the second mark instead of starting over. The newest screenshot gets a mark only when the next request may need it: when it is read before the user's words arrive, when the user has just spoken, or when the grammar is off. On other turns a mark would only take time, about 9 ms.

**Long sessions.** The oldest small screenshots have to be collapsed to text at some point, because ninfer takes 32,768 image tokens in a prompt. This changes the prompt near its start, and everything after that place is read again. A mark there would not help reliably: when its cache is full, ninfer keeps a marked state only if that pays off at the moment. So the session collapses as seldom as the limit allows, and prefers a time when it is idle.

**Cancelling.** If the user says something before the first token arrives, the session closes the connection and asks again with the new words. ninfer drops the state of a cancelled request, so it continues from the last mark and reads the screenshots since then again. If the user has just spoken, that is only the text after the newest screenshot. Otherwise it can be up to eight screenshots, which takes a few hundred milliseconds, once.

**Connection.** The session keeps its HTTP connection open between turns, because ninfer takes about 7 ms to accept a new one. Only cancelling closes it. If ninfer has closed an idle connection, the request is sent once more on a new one.
