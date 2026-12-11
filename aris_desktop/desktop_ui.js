// Loaded by the official node_repl MCP runtime; no private Desktop protocol.
if (!globalThis.sky) globalThis.sky = (await import('@oai/sky')).sky;
globalThis.classic = {
  async init(conversationId, projectId) {
    this.conversationId = conversationId;
    this.projectId = projectId;
    const apps = await sky.list_apps();
    const windows = apps.filter(a => a.displayName === 'ChatGPT Classic').flatMap(a => a.windows);
    if (windows.length !== 1) throw Error('Open exactly one ChatGPT Classic window');
    this.window = await sky.get_window({id:windows[0].id, app:windows[0].app});
    this.state = await sky.get_window_state({window:this.window,include_screenshot:false,include_text:true});
    await sky.activate_window({window:this.window});
    return this.read();
  },
  async read() {
    this.state = await sky.get_window_state({window:this.window,include_screenshot:false,include_text:true});
    this.window = this.state.window;
    const ax = this.state.accessibility;
    const tree = ax?.tree ?? '';
    const url = tree.match(/\d+ document .*?Value: (https:\/\/\S+)/)?.[1] ?? '';
    const field = tree.split('\n').find(l => /text field .*?(Спросить ChatGPT|Ask anything)/.test(l));
    const identity = url.match(/\/g\/(g-p-[0-9a-f]{32})(?:-[^/]+)?\/c\/([0-9a-f-]{36})(?:[?#]|$)/);
    return {url,projectId:identity?.[1] ?? null,conversationId:identity?.[2] ?? null,
      text:ax?.document_text ?? '',tree,
      draft:field?.split(' Value: ').slice(1).join(' Value: ') ?? '',
      generating:/button .*?(Остановить|Stop generating)/.test(tree)};
  },
  async open() {
    let s = await this.read();
    if (this.matches(s)) return s;
    this.state = await sky.get_window_state({window:this.window,include_screenshot:true,include_text:true});
    const link = this.state.accessibility.tree.split('\n').find(l => /hyperlink/.test(l) && l.includes('/g/'+this.projectId) && l.includes('/c/'+this.conversationId));
    if (!link) throw Error('Open the supervisor conversation in Classic');
    const index = Number(link.trim().match(/^\d+/)[0]);
    await sky.click({window:this.window,element_index:index});
    return this.read();
  },
  async latest() {
    const s = await this.read();
    if (!this.matches(s)) return s;
    this.state = await sky.get_window_state({window:this.window,include_screenshot:true,include_text:true});
    const shot=this.state.screenshots?.[0];
    if (!shot || this.state.screenshots.length!==1) throw Error('Close popup windows before observing reply');
    await sky.scroll({window:this.window,x:Math.round(shot.width*.7),y:Math.round(shot.height*.45),scrollX:0,scrollY:5000});
    return this.read();
  },
  async copyPage() {
    let s=await this.read();
    if (!this.matches(s) || s.draft.trim()) throw Error('Cannot copy from a different conversation or draft');
    this.state=await sky.get_window_state({window:this.window,include_screenshot:true,include_text:true});
    const shot=this.state.screenshots?.[0];
    if (!shot || this.state.screenshots.length!==1 || shot.width<650) throw Error('Unsupported Classic window layout');
    // Click the observed empty gutter, then copy rendered document text through normal UI.
    await sky.click({window:this.window,screenshotId:shot.id,x:350,y:Math.round(shot.height*.4)});
    s=await this.read();
    const focused=this.state.accessibility?.focused_element??'';
    if (!this.matches(s) || /text field|combo box/.test(focused)) throw Error('Document focus not confirmed');
    await sky.press_key({window:this.window,key:'Control_L+a'});
    await this.read();
    await sky.press_key({window:this.window,key:'Control_L+c'});
    return this.read();
  },
  async compose(text, attachmentNames=[]) {
    const s = await this.read();
    if (!this.matches(s)) throw Error('Supervisor conversation is not active');
    const attachmentsVisible=attachmentNames.every(name=>s.tree.includes(name));
    const hasAttachments=/Удалить вложение|Удалить файл|Remove attachment|Remove file/i.test(s.tree);
    if (s.generating || s.draft.trim() || (hasAttachments && !attachmentNames.length))
      throw Error('Supervisor is generating or has an unsent draft/attachment');
    if (!attachmentsVisible) throw Error('Expected attachments are not visible in the supervisor composer');
    // The verified Classic composer is at the bottom of its window.
    this.state = await sky.get_window_state({window:this.window,include_screenshot:true,include_text:true});
    const shot = this.state.screenshots?.[0];
    if (!shot || this.state.screenshots.length !== 1) throw Error('Close popup windows before sending');
    await sky.click({window:this.window,screenshotId:shot.id,x:Math.round(shot.width*.65),y:shot.height-50});
    this.state = await sky.get_window_state({window:this.window,include_screenshot:false,include_text:true});
    if (!this.state.accessibility?.focused_element) throw Error('Cannot verify composer focus');
    await sky.type_text({window:this.window,text});
    return this.read();
  },
  async attach(path) {
    let s=await this.read();
    if (!this.matches(s) || s.generating || s.draft.trim()) throw Error('Cannot attach outside the verified idle supervisor composer');
    this.state=await sky.get_window_state({window:this.window,include_screenshot:false,include_text:true});
    const row=this.state.accessibility?.tree.split('\n').find(l=>/button .*?(Добавить файлы и другое|Attach files and more)/i.test(l));
    if (!row) throw Error('Verified attach-files control is unavailable');
    const button=Number(row.trim().match(/^\d+/)?.[0]);
    if (!Number.isInteger(button)) throw Error('Cannot identify attach-files control');
    await sky.click({window:this.window,element_index:button});
    const windows=await sky.list_windows();
    const choices=windows.filter(w=>w.id!==this.window.id);
    if (choices.length!==1) throw Error('Native file chooser is not uniquely addressable; attachment not confirmed');
    const chooser=await sky.get_window({id:choices[0].id,app:choices[0].app});
    let state=await sky.get_window_state({window:chooser,include_screenshot:false,include_text:true});
    const field=state.accessibility?.tree.split('\n').find(l=>/(text field|combo box).*?(File name|Имя файла)/i.test(l));
    const fieldIndex=Number(field?.trim().match(/^\d+/)?.[0]);
    if (!Number.isInteger(fieldIndex)) throw Error('Native file chooser filename field is not accessible');
    await sky.set_value({window:chooser,element_index:fieldIndex,value:path});
    state=await sky.get_window_state({window:chooser,include_screenshot:false,include_text:true});
    const open=state.accessibility?.tree.split('\n').find(l=>/button .*?(Open|Открыть|Выбрать)/i.test(l));
    const openIndex=Number(open?.trim().match(/^\d+/)?.[0]);
    if (!Number.isInteger(openIndex)) throw Error('Native file chooser open button is not accessible');
    await sky.click({window:chooser,element_index:openIndex});
    this.window=await sky.get_window({id:this.window.id,app:this.window.app});
    s=await this.read();
    const name=path.split(/[\\/]/).at(-1);
    if (!this.matches(s) || !s.tree.includes(name)) throw Error('Selected attachment is not visible in the verified conversation composer');
    return s;
  },
  async submit(expected, attachmentNames=[]) {
    const normalize = x => x.replace(/\s+/g,' ').trim();
    const marker = expected.match(/^\[ARIS_REQ [^\]]+\]/)?.[0];
    const wrapper = marker+' Полное задание, MEMORY и первичные файлы находятся во вложении с вставленным текстом. Прочитай его целиком и ответь в заданном там формате ARIS_CONTROL_BEGIN/END.';
    let s;
    for(let i=0;i<10;i++) {
      s = await this.read();
      if (normalize(s.draft)===normalize(expected) || (marker && s.tree.includes(marker) && /Удалить вложение с вставленным текстом/.test(s.tree))) break;
      await new Promise(resolve => setTimeout(resolve,300));
    }
    const pasted = marker && s.tree.includes(marker) && /Удалить вложение с вставленным текстом/.test(s.tree);
    if (pasted && !s.draft.trim()) {
      await sky.type_text({window:this.window,text:wrapper});
      for(let i=0;i<10;i++) {
        s=await this.read();
        if(normalize(s.draft)===normalize(wrapper))break;
        await new Promise(resolve=>setTimeout(resolve,300));
      }
    }
    if (!this.matches(s) || !attachmentNames.every(name=>s.tree.includes(name)) ||
        !(normalize(s.draft)===normalize(expected) || (pasted && normalize(s.draft)===normalize(wrapper))))
      throw Error('Draft does not match pending message; refusing to send');
    await sky.press_key({window:this.window,key:'Return'});
    return this.read();
  },
  matches(state) { return state.projectId===this.projectId && state.conversationId===this.conversationId; }
};
nodeRepl.write('ARIS_UI_READY');
