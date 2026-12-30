package ipc

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"sync"
)

const (
	MsgWorkerCmd byte = 1
	MsgWorkerEvt byte = 2
	MsgWorkerPCM byte = 3

	MaxWorkerMsgBytes = 8 * 1024 * 1024
)

type WorkerCommand struct {
	Cmd       string  `json:"cmd"` // warmup, synthesize, cancel, cancel_all, unload, shutdown
	Epoch     uint64  `json:"epoch,omitempty"`
	MessageID uint64  `json:"message_id,omitempty"`
	Attempt   uint32  `json:"attempt,omitempty"`
	Text      string  `json:"text,omitempty"`
	Speed     float32 `json:"speed,omitempty"`
}

type WorkerEvent struct {
	Event        string  `json:"event"` // ready, synth_started, synth_done, synth_cancelled, synth_error, unloaded
	Epoch        uint64  `json:"epoch,omitempty"`
	MessageID    uint64  `json:"message_id,omitempty"`
	Attempt      uint32  `json:"attempt,omitempty"`
	PackID       string  `json:"pack_id,omitempty"`
	Provider     string  `json:"provider,omitempty"`
	SampleRate   uint32  `json:"sample_rate,omitempty"`
	TotalSamples uint64  `json:"total_samples,omitempty"`
	FirstChunkMs float64 `json:"first_chunk_ms,omitempty"`
	TotalSynthMs float64 `json:"total_synth_ms,omitempty"`
	ErrorCode    int32   `json:"error_code,omitempty"`
	Detail       string  `json:"detail,omitempty"`
}

type WorkerConn struct {
	rw  io.ReadWriteCloser
	wmu sync.Mutex
}

func NewWorkerConn(rw io.ReadWriteCloser) *WorkerConn {
	return &WorkerConn{rw: rw}
}

func (c *WorkerConn) Close() error { return c.rw.Close() }

func (c *WorkerConn) writeMsg(msgType byte, payload []byte) error {
	c.wmu.Lock()
	defer c.wmu.Unlock()
	var hdr [5]byte
	hdr[0] = msgType
	binary.LittleEndian.PutUint32(hdr[1:5], uint32(len(payload)))
	if _, err := c.rw.Write(hdr[:]); err != nil {
		return err
	}
	if len(payload) > 0 {
		if _, err := c.rw.Write(payload); err != nil {
			return err
		}
	}
	return nil
}

func (c *WorkerConn) SendCommand(cmd WorkerCommand) error {
	b, err := json.Marshal(cmd)
	if err != nil {
		return err
	}
	return c.writeMsg(MsgWorkerCmd, b)
}

func (c *WorkerConn) SendEvent(ev WorkerEvent) error {
	b, err := json.Marshal(ev)
	if err != nil {
		return err
	}
	return c.writeMsg(MsgWorkerEvt, b)
}

func (c *WorkerConn) SendPCM(h PCMFrameHeader, payload []byte) error {
	h.PayloadBytes = uint32(len(payload))
	hdr := EncodePCMHeader(h)
	buf := make([]byte, PCMHeaderBytes+len(payload))
	copy(buf[:PCMHeaderBytes], hdr[:])
	copy(buf[PCMHeaderBytes:], payload)
	return c.writeMsg(MsgWorkerPCM, buf)
}

func (c *WorkerConn) ReadRaw() (byte, []byte, error) {
	var hdr [5]byte
	if _, err := io.ReadFull(c.rw, hdr[:]); err != nil {
		return 0, nil, err
	}
	msgType := hdr[0]
	n := binary.LittleEndian.Uint32(hdr[1:5])
	if n > MaxWorkerMsgBytes {
		return 0, nil, fmt.Errorf("worker message too large: %d", n)
	}
	payload := make([]byte, n)
	if n > 0 {
		if _, err := io.ReadFull(c.rw, payload); err != nil {
			return 0, nil, err
		}
	}
	return msgType, payload, nil
}
