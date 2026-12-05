/** Play a decoded WAV and report its position using the same audio clock. */
export class PreviewAudio {
  private context?: AudioContext;
  private output?: GainNode;
  private volume = 1;
  private buffer?: AudioBuffer;
  private source?: AudioBufferSourceNode;
  private startedAt = 0;
  private offset = 0;

  constructor(private readonly ended: () => void) {}

  decode(bytes: ArrayBuffer) {
    this.context ??= new AudioContext();
    return this.context.decodeAudioData(bytes);
  }

  preparePlayback() {
    this.context ??= new AudioContext();
    return this.context.resume();
  }

  setVolume(volume: number) {
    this.volume = volume;
    if (this.output && this.context) this.output.gain.setTargetAtTime(volume, this.context.currentTime, 0.01);
  }

  get position() {
    const elapsed = this.source && this.context ? this.context.currentTime - this.startedAt : 0;
    return Math.min(this.buffer?.duration ?? 0, this.offset + elapsed);
  }

  get playing() {
    return this.source !== undefined;
  }

  setBuffer(buffer?: AudioBuffer) {
    this.stopSource();
    this.buffer = buffer;
    this.offset = 0;
  }

  async play() {
    const buffer = this.buffer;
    const context = this.context;
    if (!buffer || !context || this.playing) return;
    await context.resume();

    // The selected take can change while the audio device starts.
    if (buffer !== this.buffer || this.playing) return;
    if (this.offset >= buffer.duration) this.offset = 0;
    this.startSource(context, buffer);
  }

  pause() {
    this.offset = this.position;
    this.stopSource();
  }

  seek(seconds: number) {
    if (!this.context || !this.buffer) return;
    const wasPlaying = this.playing;
    this.stopSource();
    this.offset = Math.max(0, Math.min(seconds, this.buffer.duration));
    if (wasPlaying) {
      if (this.offset < this.buffer.duration) this.startSource(this.context, this.buffer);
      else this.ended();
    }
  }

  async close() {
    this.setBuffer();
    await this.context?.close();
  }

  private startSource(context: AudioContext, buffer: AudioBuffer) {
    const source = context.createBufferSource();
    source.buffer = buffer;
    if (!this.output) {
      this.output = context.createGain();
      this.output.gain.value = this.volume;
      this.output.connect(context.destination);
    }
    source.connect(this.output);
    source.onended = () => {
      this.source = undefined;
      source.disconnect();
      this.offset = buffer.duration;
      this.ended();
    };
    this.startedAt = context.currentTime;
    source.start(this.startedAt, this.offset);
    this.source = source;
  }

  private stopSource() {
    if (!this.source) return;
    this.source.onended = null;
    this.source.stop();
    this.source.disconnect();
    this.source = undefined;
  }
}
