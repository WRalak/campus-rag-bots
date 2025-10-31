# bot/app.py
from fastapi import FastAPI, Request, Form
from twilio.twiml.messaging_response import MessagingResponse
from rag.chain import answer_question
import os

app = FastAPI()

@app.post("/whatsapp")
async def whatsapp_webhook(
    request: Request,
    From: str = Form(...),
    Body: str = Form(...)
):
    question = Body.strip()
    answer = answer_question(question)

    resp = MessagingResponse()
    msg = resp.message()
    msg.body(answer)
    return str(resp)