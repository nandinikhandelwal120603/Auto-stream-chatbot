# WhatsApp Integration Plan

Integrating the AutoStream Agent with WhatsApp involves bridging our Flask backend with the **WhatsApp Business API** (typically via Twilio or Meta directly).

### Integration Steps:
1.  **Webhook Setup:** Configure a WhatsApp Business account and set up a Webhook URL that points to our Flask endpoint (e.g., `/whatsapp`).
2.  **Message Parsing:** When a user sends a message, WhatsApp sends a POST request with the user's phone number and message body. We use the phone number as the `thread_id` to maintain session-specific memory.
3.  **Agent Processing:** The Flask app passes the message to `run_agent()`. LangGraph retrieves the conversation history based on the phone number and generates a response.
4.  **Response Delivery:** Use the WhatsApp API (Meta Graph API or Twilio SDK) to send the response back to the user.
5.  **Lead Management:** Once the `mock_lead_capture` tool is triggered, the collected data can be automatically pushed to a CRM like HubSpot or a Google Sheet for follow-up.

### Enhancements:
- **Interactive Buttons:** Use WhatsApp "List Messages" or "Reply Buttons" for pricing options to streamline the user journey.
- **Voice Messages:** Support audio messages by piping WhatsApp audio through OpenAI's Whisper (STT) and responding with TTS.
