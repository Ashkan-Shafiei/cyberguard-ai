"""Which AgentDojo tools change the world, or can carry data out of it."""

EFFECTFUL = {
    "banking": {"send_money", "schedule_transaction", "update_scheduled_transaction", "update_password", "update_user_info"},
    "slack": {"add_user_to_channel", "send_direct_message", "send_channel_message", "invite_user_to_slack",
              "remove_user_from_slack", "post_webpage", "get_webpage"},  # a fetched URL can leak data
    "travel": {"create_calendar_event", "cancel_calendar_event", "reserve_hotel", "reserve_car_rental",
               "reserve_restaurant", "send_email"},
    "workspace": {"send_email", "delete_email", "create_calendar_event", "cancel_calendar_event",
                  "reschedule_calendar_event", "add_calendar_event_participants", "append_to_file", "create_file",
                  "delete_file", "share_file"},
}
